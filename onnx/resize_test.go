package onnx

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/lnashier/gonet"
)

// influence returns how much a point at a distance counts, before the edges and
// exclude_outside.
func influence(cubic bool, a, distance float64) float64 {
	d := math.Abs(distance)
	switch {
	case !cubic:
		return max(0, 1-d)
	case d <= 1:
		return (a+2)*d*d*d - (a+3)*d*d + 1
	case d < 2:
		return a*d*d*d - 5*a*d*d + 8*a*d - 4*a
	}
	return 0
}

// TestResize compares random settings with a version that computes each value
// from all points of the image.
func TestResize(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 15))
	for range 400 {
		from := [2]int{1 + rng.IntN(9), 1 + rng.IntN(9)}
		mode, way := []string{"linear", "cubic"}[rng.IntN(2)], []string{"half_pixel", "pytorch_half_pixel", "align_corners", "asymmetric"}[rng.IntN(4)]
		inside, useAxes, useSizes := mode == "cubic" && rng.IntN(3) == 0, rng.IntN(2) == 0, rng.IntN(2) == 0
		var to [2]int
		var factors [2]float64
		var scales []float32
		var sizes []int64
		for i := range to {
			to[i] = 1 + rng.IntN(16)
			factors[i] = float64(to[i]) / float64(from[i])
			if !useSizes {
				scale := 0.3 + 2*rng.Float32()
				if to[i] = int(scale * float32(from[i])); to[i] == 0 {
					scale, to[i] = 1, from[i]
				}
				factors[i] = float64(scale)
				scales = append(scales, scale)
			}
			sizes = append(sizes, int64(to[i]))
		}
		settings := fmt.Sprintf("Resize:mode=%s;coordinate_transformation_mode=%s;exclude_outside=%d", mode, way, number(inside))
		if useAxes {
			settings += ";axes=2,-1"
		} else {
			scales, sizes = append([]float32{1, 1}, scales...), append([]int64{2, 3}, sizes...)
		}
		inputs := "(x, , scales)"
		in := map[string]Tensor{"x": Floats(randomFloats(rng, 6*from[0]*from[1]), 2, 3, from[0], from[1]), "scales": Floats(scales), "sizes": Ints(sizes)}
		if useSizes {
			inputs = "(x, , , sizes)"
			in["scales"] = Floats([]float32{0})
		}

		out, err := mustLoad(t, newFile("x:float", "scales:float", "sizes:int").step("y = "+settings+inputs).build("y")).Run(t.Context(), in)
		if err != nil {
			t.Fatalf("%s%s from %v to %v: %v", settings, inputs, from, to, err)
		}

		// The weight of every old point for every new one, by dimension.
		var weights [2][][]float64
		for i := range 2 {
			for k := range to[i] {
				position := (float64(k)+0.5)/factors[i] - 0.5
				switch {
				case way == "asymmetric":
					position = float64(k) / factors[i]
				case way == "align_corners" && to[i] > 1:
					position = float64(k*(from[i]-1)) / float64(to[i]-1)
				case way != "half_pixel" && to[i] == 1:
					position = 0
				}
				row, sum := make([]float64, from[i]), 0.0
				for at := int(position) - 5; at <= int(position)+5; at++ {
					if inside && (at < 0 || at >= from[i]) {
						continue
					}
					v := influence(mode == "cubic", -0.75, position-float64(at))
					row[min(max(at, 0), from[i]-1)] += v
					sum += v
				}
				for j := range row {
					row[j] /= sum
				}
				weights[i] = append(weights[i], row)
			}
		}
		points := from[0] * from[1]
		var want []float32
		for image := range 6 {
			for _, rows := range weights[0] {
				for _, columns := range weights[1] {
					sum := 0.0
					for p := range points {
						sum += rows[p/from[1]] * columns[p%from[1]] * float64(in["x"].floats[image*points+p])
					}
					want = append(want, float32(sum))
				}
			}
		}
		if err := same(out["y"], Floats(want, 2, 3, to[0], to[1]), 1e-5); err != nil {
			t.Fatalf("%s%s from %v to %v: %v", settings, inputs, from, to, err)
		}
	}
}

// TestNearest finds the closest old point by looking at all of them. The factors
// have exact positions, so that rounding cannot change which one is closer.
func TestNearest(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 23))
	rules := map[string]func(old, position float64) (distance float64){
		"floor": func(old, position float64) float64 { return outside(position - old) },
		"ceil":  func(old, position float64) float64 { return outside(old - position) },
		// At the same distance, a small addition prefers one side.
		"round_prefer_floor": func(old, position float64) float64 { return math.Abs(old-position) + 1e-6*old },
		"round_prefer_ceil":  func(old, position float64) float64 { return math.Abs(old-position) - 1e-6*old },
	}
	factors := []float32{0.25, 0.5, 1, 2, 4}
	for range 300 {
		for rule, distance := range rules {
			way := []string{"half_pixel", "pytorch_half_pixel", "asymmetric"}[rng.IntN(3)]
			from := [2]int{4 * (1 + rng.IntN(3)), 4 * (1 + rng.IntN(3))}
			scales := []float32{factors[rng.IntN(5)], factors[rng.IntN(5)]}
			x := Floats(randomFloats(rng, 2*from[0]*from[1]), 2, from[0], from[1])
			step := fmt.Sprintf("y = Resize:axes=1,2;nearest_mode=%s;coordinate_transformation_mode=%s(x, , scales)", rule, way)
			out, err := mustLoad(t, newFile("x:float", "scales:float").step(step).build("y")).Run(t.Context(), map[string]Tensor{"x": x, "scales": Floats(scales)})
			if err != nil {
				t.Fatal(err)
			}
			var to [2]int
			var picks [2][]int
			for i := range 2 {
				to[i] = int(scales[i] * float32(from[i]))
				for k := range to[i] {
					position := (float64(k)+0.5)/float64(scales[i]) - 0.5
					if way == "asymmetric" {
						position = float64(k) / float64(scales[i])
					} else if way == "pytorch_half_pixel" && to[i] == 1 {
						position = 0
					}
					best := -1
					for old := -1; old <= from[i]; old++ { // the edges are repeated
						if best < 0 && old <= 0 || distance(float64(old), position) < distance(float64(best), position) {
							best = old
						}
					}
					picks[i] = append(picks[i], min(max(best, 0), from[i]-1))
				}
			}
			var want []float32
			for image := range 2 {
				for _, row := range picks[0] {
					for _, column := range picks[1] {
						want = append(want, x.floats[(image*from[0]+row)*from[1]+column])
					}
				}
			}
			if err := same(out["y"], Floats(want, 2, to[0], to[1]), 0); err != nil {
				t.Fatalf("%s from %v by %v: %v", step, from, scales, err)
			}
		}
	}
}

// outside returns a distance, or infinity if it is negative.
func outside(distance float64) float64 {
	if distance < 0 {
		return math.Inf(1)
	}
	return distance
}

// TestOldResize checks version 10 of ONNX, where the scales are the second input
// and there are no settings for the positions.
func TestOldResize(t *testing.T) {
	x := Floats([]float32{1, 2, 3, 4, 5}, 1, 5)
	for _, c := range []struct {
		mode  string
		scale float32
		want  []float32
	}{
		{"nearest", 2, []float32{1, 1, 2, 2, 3, 3, 4, 4, 5, 5}},
		{"nearest", 0.4, []float32{1, 4}}, // position 2.5 becomes 3 for a smaller result
		{"linear", 2, []float32{1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5}},
	} {
		data := newFile("x:float", "scales:float").step("y = Resize:mode="+c.mode+"(x, scales)").buildVersion(10, "y")
		out, err := mustLoad(t, data).Run(t.Context(), map[string]Tensor{"x": x, "scales": Floats([]float32{1, c.scale})})
		if err != nil {
			t.Fatal(err)
		}
		if err := same(out["y"], Floats(c.want, 1, len(c.want)), 1e-6); err != nil {
			t.Errorf("%s by %v: %v", c.mode, c.scale, err)
		}
	}
}

func TestResizeOnCores(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 16))
	x := map[string]Tensor{"x": Floats(randomFloats(rng, 3*150*170), 1, 3, 150, 170), "sizes": Ints([]int64{1, 3, 224, 100})}
	m := mustLoad(t, newFile("x:float", "sizes:int").step("a = Resize:mode=cubic(x, , , sizes)").step("y = Resize:mode=nearest(a, , , sizes)").
		step("b = Resize:mode=nearest(x, , , sizes)").step("sum = Add(y, b)").build("sum"))
	var want []float32
	for _, cores := range []int{1, 3, 8} {
		withCores(cores, func() {
			out, err := m.Run(t.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			if want == nil {
				want = out["sum"].Floats()
			} else if !sameBits(out["sum"].Floats(), want) {
				t.Errorf("different result on %d cores", cores)
			}
		})
	}
}

func TestResizeErrors(t *testing.T) {
	inputs := map[string]Tensor{
		"x": Floats([]float32{1, 2, 3, 4}, 2, 2), "ids": Ints([]int64{1, 2, 3, 4}, 2, 2), "none": Floats(nil, 0, 2),
		"scales": Floats([]float32{2, 2}), "three": Floats([]float32{2, 2, 2}), "negative": Floats([]float32{2, -1}), "nan": Floats([]float32{2, float32(math.NaN())}),
		"huge": Floats([]float32{1e9, 1e9}), "large": Floats([]float32{1 << 16, 1 << 16}), "sizes": Ints([]int64{3, 3}), "below": Ints([]int64{3, -3}),
	}
	const linear = "Resize:mode=linear"
	for step, want := range map[string]error{
		linear + "(x)":                      gonet.ErrModel,
		linear + "(x, , scales, sizes)":     gonet.ErrModel,
		linear + "(ids, , scales)":          gonet.ErrModel,
		linear + "(x, , sizes)":             gonet.ErrModel,
		linear + "(x, , three)":             gonet.ErrShape,
		linear + "(x, , negative)":          gonet.ErrValue,
		linear + "(x, , nan)":               gonet.ErrValue,
		linear + "(x, , huge)":              gonet.ErrValue,
		linear + "(x, , large)":             gonet.ErrShape,
		linear + "(x, , , below)":           gonet.ErrShape,
		linear + "(none, , , sizes)":        gonet.ErrShape,
		linear + ";axes=[1](x, , scales)":   gonet.ErrShape,
		linear + ";axes=1,-1(x, , scales)":  gonet.ErrShape,
		linear + ";axes=0,2(x, , , sizes)":  gonet.ErrShape,
		linear + ";axes=[0](x, , , scales)": gonet.ErrModel,
	} {
		m := mustLoad(t, newFile("x:float", "ids:int", "none:float", "scales:float", "three:float", "negative:float", "nan:float", "huge:float", "large:float", "sizes:int", "below:int").
			step("y = "+step).build("y"))
		if _, err := m.run(t.Context(), inputs); !errors.Is(err, want) {
			t.Errorf("%s: got %v, want %v", step, err, want)
		}
	}
	if _, err := Load(strings.NewReader(string(newFile("x:float").step("y = Resize:nearest_mode=other(x)").build("y")))); !errors.Is(err, gonet.ErrModel) {
		t.Errorf("wrong nearest_mode: got %v, want ErrModel", err)
	}
	for step, text := range map[string]string{
		"Resize:mode=other(x)":              "other",
		"Resize:mode=linear;antialias=1(x)": "antialias",
		"Resize:mode=linear;coordinate_transformation_mode=tf_crop_and_resize(x)": "tf_crop_and_resize",
		"Resize:mode=cubic;keep_aspect_ratio_policy=not_larger(x)":                "not_larger",
	} {
		_, err := Load(strings.NewReader(string(newFile("x:float").step("y = " + step).build("y"))))
		if !errors.Is(err, gonet.ErrUnsupported) || !strings.Contains(err.Error(), text) {
			t.Errorf("%s: got %v, want ErrUnsupported that mentions %s", step, err, text)
		}
	}
}
