package onnx

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/lnashier/gonet"
)

// randomWindow returns random settings for a window on an image of the given
// size, and how to write them in a model. The window may be larger than the
// image if there are enough empty points.
func randomWindow(rng *rand.Rand, image [2]int, dimensions int) (window, string) {
	for {
		w := window{size: [2]int{1, 1}, step: [2]int{1, 1}, spread: [2]int{1, 1}, dimensions: dimensions}
		var size, step, spread, before, after []string
		for i := 2 - dimensions; i < 2; i++ {
			w.size[i], w.step[i], w.spread[i] = 1+rng.IntN(4), 1+rng.IntN(3), 1+rng.IntN(3)
			w.before[i], w.after[i] = rng.IntN(w.size[i]), rng.IntN(w.size[i])
			size, step, spread = append(size, fmt.Sprint(w.size[i])), append(step, fmt.Sprint(w.step[i])), append(spread, fmt.Sprint(w.spread[i]))
			before, after = append(before, fmt.Sprint(w.before[i])), append(after, fmt.Sprint(w.after[i]))
		}
		settings := fmt.Sprintf("kernel_shape=[%s];strides=[%s];dilations=[%s]", strings.Join(size, ","), strings.Join(step, ","), strings.Join(spread, ","))
		if w.auto = []string{"", "", "SAME_UPPER", "SAME_LOWER", "VALID"}[rng.IntN(5)]; w.auto != "" {
			settings += ";auto_pad=" + w.auto
			w.before, w.after = [2]int{}, [2]int{}
		} else {
			settings += ";pads=[" + strings.Join(append(before, after...), ",") + "]"
		}
		if _, _, err := w.fit(image); err == nil {
			return w, settings
		}
	}
}

// slowWindows calls f for each point of each window, without any shortcuts. The
// point is -1 if it is outside the image.
func slowWindows(w window, image, out [2]int, f func(at, k, point int)) {
	for at := range out[0] * out[1] {
		for k := range w.size[0] * w.size[1] {
			row := at/out[1]*w.step[0] + k/w.size[1]*w.spread[0] - w.before[0]
			column := at%out[1]*w.step[1] + k%w.size[1]*w.spread[1] - w.before[1]
			point := -1
			if row >= 0 && row < image[0] && column >= 0 && column < image[1] {
				point = row*image[1] + column
			}
			f(at, k, point)
		}
	}
}

func imageShape(images, channels int, size [2]int, dimensions int) []int {
	return append([]int{images, channels}, size[2-dimensions:]...)
}

func TestConvolution(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 12))
	for i := range 500 {
		dimensions := 1 + rng.IntN(2)
		largest, most := 12, 3
		if i%5 == 0 {
			largest, most = 45, 20 // for whole tiles
		}
		image := [2]int{1, 1 + rng.IntN(largest)}
		if dimensions == 2 {
			image[0] = 1 + rng.IntN(largest)
		}
		w, settings := randomWindow(rng, image, dimensions)
		groups, depth, each, images := 1+rng.IntN(3), 1+rng.IntN(3), 1+rng.IntN(most), 1+rng.IntN(2)
		channels, count := groups*depth, groups*each
		points, filterPoints := image[0]*image[1], w.size[0]*w.size[1]
		x := Floats(randomFloats(rng, images*channels*points), imageShape(images, channels, image, dimensions)...)
		filters := Floats(randomFloats(rng, count*depth*filterPoints), imageShape(count, depth, w.size, dimensions)...)
		offsets := Floats(randomFloats(rng, count))
		step := fmt.Sprintf("y = Conv:group=%d;%s(x, filters, offsets)", groups, settings)

		out, err := mustLoad(t, newFile("x:float", "filters:float", "offsets:float").step(step).build("y")).
			Run(t.Context(), map[string]Tensor{"x": x, "filters": filters, "offsets": offsets})
		if err != nil {
			t.Fatalf("%s for %v: %v", step, x.shape, err)
		}
		w, size, _ := w.fit(image)
		outPoints := size[0] * size[1]
		want := make([]float32, images*count*outPoints)
		for i := range images * count {
			filter := i % count
			sums := make([]float64, outPoints)
			for c := range depth {
				channel := i/count*channels + filter/each*depth + c
				slowWindows(w, image, size, func(at, k, point int) {
					if point >= 0 {
						sums[at] += float64(x.floats[channel*points+point]) * float64(filters.floats[(filter*depth+c)*filterPoints+k])
					}
				})
			}
			for j, sum := range sums {
				want[i*outPoints+j] = float32(sum + float64(offsets.floats[filter]))
			}
		}
		if err := same(out["y"], Floats(want, imageShape(images, count, size, dimensions)...), 1e-5); err != nil {
			t.Fatalf("%s for %v: %v", step, x.shape, err)
		}
	}
}

func TestPools(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 13))
	for range 400 {
		dimensions := 1 + rng.IntN(2)
		image := [2]int{1, 1 + rng.IntN(12)}
		if dimensions == 2 {
			image[0] = 1 + rng.IntN(12)
		}
		w, settings := randomWindow(rng, image, dimensions)
		w.roundUp = rng.IntN(2) == 1
		settings += fmt.Sprintf(";ceil_mode=%d", number(w.roundUp))
		x := Floats(randomFloats(rng, 6*image[0]*image[1]), imageShape(2, 3, image, dimensions)...)
		f := newFile("x:float").step("largest = MaxPool:" + settings + "(x)").step("average = AveragePool:" + settings + "(x)").
			step("all = AveragePool:count_include_pad=1;" + settings + "(x)")
		out, err := mustLoad(t, f.build("largest", "average", "all")).run(t.Context(), map[string]Tensor{"x": x})
		if err != nil {
			t.Fatalf("%s for %v: %v", settings, x.shape, err)
		}
		w, size, _ := w.fit(image)
		points, outPoints := image[0]*image[1], size[0]*size[1]
		want := map[string][]float32{}
		for c := range 6 {
			largest, sums := make([]float64, outPoints), make([]float64, outPoints)
			inside, near := make([]float64, outPoints), make([]float64, outPoints)
			for i := range largest {
				largest[i] = math.Inf(-1)
			}
			slowWindows(w, image, size, func(at, k, point int) {
				if point >= 0 {
					v := float64(x.floats[c*points+point])
					largest[at], sums[at] = max(largest[at], v), sums[at]+v
					inside[at]++
				}
				// With empty points, those after the end still do not count.
				row, column := at/size[1]*w.step[0]+k/w.size[1]*w.spread[0], at%size[1]*w.step[1]+k%w.size[1]*w.spread[1]
				if row < image[0]+w.before[0]+w.after[0] && column < image[1]+w.before[1]+w.after[1] {
					near[at]++
				}
			})
			for i := range largest {
				want["largest"] = append(want["largest"], float32(largest[i]))
				want["average"] = append(want["average"], float32(sums[i]/inside[i]))
				want["all"] = append(want["all"], float32(sums[i]/near[i]))
			}
		}
		for name, values := range want {
			if err := same(out[name], Floats(values, imageShape(2, 3, size, dimensions)...), 1e-6); err != nil {
				t.Fatalf("%s, %s for %v: %v", name, settings, x.shape, err)
			}
		}
	}
}

// TestImagesOnCores checks that several cores give the same result as one, for
// images that are large enough to share the work.
func TestImagesOnCores(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 14))
	settings := func(n int) Tensor { return Floats(randomFloats(rng, n)) }
	m := mustLoad(t, newFile("x:float", "w:float", "d:float", "n:float", "v:float").
		step("a = Conv:pads=1,1,1,1(x, w)").step("b = BatchNormalization(a, n, n, n, v)").step("c = Clip(b)").
		step("d1 = Conv:group=8;pads=1,1,1,1;strides=2,2(c, d)").step("e = MaxPool:kernel_shape=3,3(d1)").
		step("f = AveragePool:kernel_shape=2,2(e)").step("g = GlobalAveragePool(b)").step("y = Flatten(f)").build("y", "g"))
	in := map[string]Tensor{"x": Floats(randomFloats(rng, 3*90*90), 1, 3, 90, 90), "w": Floats(randomFloats(rng, 8*3*9), 8, 3, 3, 3),
		"d": Floats(randomFloats(rng, 8*9), 8, 1, 3, 3), "n": settings(8), "v": Floats(slices.Repeat([]float32{2}, 8))}
	var want map[string]Tensor
	for _, cores := range []int{1, 3, 8} {
		withCores(cores, func() {
			out, err := m.Run(t.Context(), in)
			if err != nil {
				t.Fatal(err)
			}
			if want == nil {
				want = out
			}
			for name := range out {
				if !sameBits(out[name].Floats(), want[name].Floats()) {
					t.Errorf("%s differs on %d cores", name, cores)
				}
			}
		})
	}
}

func TestImageErrors(t *testing.T) {
	x := Floats(make([]float32, 2*4*5*5), 2, 4, 5, 5)
	w := Floats(make([]float32, 4*4*3*3), 4, 4, 3, 3)
	big := Floats(make([]float32, 4), 1, 1, 1, 4)
	for step, want := range map[string]error{
		"Conv:group=2(x, w)":          gonet.ErrShape,
		"Conv:group=3(x, w)":          gonet.ErrShape,
		"Conv:kernel_shape=2,2(x, w)": gonet.ErrShape,
		"Conv:strides=[1](x, w)":      gonet.ErrShape,
		"Conv:dilations=3,3(x, w)":    gonet.ErrShape, // larger than the image
		"Conv(x, w, x)":               gonet.ErrShape,
		"Conv(x)":                     gonet.ErrModel,
		"Conv(ids, w)":                gonet.ErrModel,
		"Conv(flat, w)":               gonet.ErrShape,
		"Conv(solid, solid)":          gonet.ErrUnsupported,
		"MaxPool:kernel_shape=6,6(x)": gonet.ErrShape,
		"MaxPool:kernel_shape=1,1;pads=30000,30000,30000,30000(huge)": gonet.ErrShape, // too large a result
		"GlobalAveragePool(flat)":                                     gonet.ErrShape,
		"Flatten:axis=5(x)":                                           gonet.ErrShape,
		"Clip(x, x)":                                                  gonet.ErrShape,
		"Clip(x, ids)":                                                gonet.ErrModel,
		"BatchNormalization(x, flat, flat, flat, flat)":               gonet.ErrShape,
	} {
		m := mustLoad(t, newFile("x:float", "w:float", "flat:float", "solid:float", "ids:int", "huge:float").step("y = "+step).build("y"))
		_, err := m.Run(t.Context(), map[string]Tensor{"x": x, "w": w, "flat": Floats(make([]float32, 6), 2, 3), "solid": Floats(make([]float32, 8), 1, 1, 2, 2, 2), "ids": Ints([]int64{1}), "huge": big})
		if !errors.Is(err, want) {
			t.Errorf("%s: got %v, want %v", step, err, want)
		}
	}
	for step, want := range map[string]error{
		"Conv:strides=0,1(x, x)":                            gonet.ErrModel,
		"Conv:strides=1,99999(x, x)":                        gonet.ErrModel,
		"Conv:strides=1,1;dilations=[1](x, x)":              gonet.ErrModel,
		"Conv:pads=1,1,1(x, x)":                             gonet.ErrModel,
		"Conv:pads=1,1,1,-1(x, x)":                          gonet.ErrModel,
		"Conv:auto_pad=OTHER(x, x)":                         gonet.ErrModel,
		"Conv:group=0(x, x)":                                gonet.ErrModel,
		"MaxPool(x)":                                        gonet.ErrModel,
		"AveragePool:kernel_shape=2,2,2(x)":                 gonet.ErrUnsupported,
		"BatchNormalization:training_mode=1(x, x, x, x, x)": gonet.ErrUnsupported,
	} {
		if _, err := Load(strings.NewReader(string(newFile("x:float").step("y = " + step).build("y")))); !errors.Is(err, want) {
			t.Errorf("%s: got %v, want %v", step, err, want)
		}
	}
}
