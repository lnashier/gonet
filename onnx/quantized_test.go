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

// randomBytes returns 8-bit integers as the package holds them, and as numbers.
func randomBytes(rng *rand.Rand, k kind, n int) ([]uint8, []int64) {
	bytes, values := make([]uint8, n), make([]int64, n)
	for i := range bytes {
		bytes[i] = uint8(rng.IntN(256))
		if rng.IntN(4) == 0 {
			bytes[i] = []uint8{0, 127, 128, 255}[rng.IntN(4)] // the ends of the range
		}
		values[i] = k.byteValue(bytes[i])
	}
	return bytes, values
}

// onnxKind has the numbers of the kinds in a file.
var onnxKind = map[kind]uint64{byteKind: 2, signedKind: 3}

// TestMatMulInteger compares with a multiplication of integers, for constant and
// other weights, one and several zeros, and with the steps that are merged.
func TestMatMulInteger(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 25))
	for _, s := range [][3]int{{1, 1, 1}, {3, 5, 7}, {tileRows + 1, 300, 2*tileColumns + 3}, {40, 2*blockDepth + 9, tileColumns}, {130, 256, 100}} {
		for _, kinds := range [][2]kind{{byteKind, signedKind}, {byteKind, byteKind}, {signedKind, signedKind}} {
			for _, several := range []bool{false, true} {
				rows, inner, columns := s[0], s[1], s[2]
				_, a := randomBytes(rng, kinds[0], rows*inner)
				weights, b := randomBytes(rng, kinds[1], inner*columns)
				_, zeroA := randomBytes(rng, kinds[0], 1)
				count := 1
				if several {
					count = columns
				}
				zeroBytes, zeroB := randomBytes(rng, kinds[1], count)
				scale := []float32{0.0123}

				ints, floats := make([]int64, rows*columns), make([]float32, rows*columns)
				for i := range ints {
					for k := range inner {
						ints[i] += (a[i/columns*inner+k] - zeroA[0]) * (b[k*columns+i%columns] - zeroB[i%columns%count])
					}
					floats[i] = float32(ints[i]) * scale[0]
				}

				kindA, kindB := []string{"", "", "", "uint8", "int8"}[kinds[0]], []string{"", "", "", "uint8", "int8"}[kinds[1]]
				f := newFile("a:"+kindA, "za:"+kindA, "b:"+kindB, "zb:"+kindB, "scale:float").
					constant("w", weights, onnxKind[kinds[1]], uint64(inner), uint64(columns)).constant("zw", zeroBytes, onnxKind[kinds[1]], uint64(count)).
					step("y = MatMulInteger(a, b, za, zb)").step("prepared = MatMulInteger(a, w, za, zw)").
					step("m = MatMulInteger(a, w, za, zw)").step("c = Cast:to=1(m)").step("merged = Mul(c, scale)")
				inputs := map[string]Tensor{"a": Ints(a, rows, inner), "za": Ints(zeroA), "b": Ints(b, inner, columns), "zb": Ints(zeroB), "scale": Floats(scale)}
				for _, cores := range []int{1, 4} {
					withCores(cores, func() {
						out, err := mustLoad(t, f.build("y", "prepared", "merged")).Run(t.Context(), inputs)
						if err != nil {
							t.Fatal(err)
						}
						for _, name := range []string{"y", "prepared"} {
							if err := same(out[name], Ints(ints, rows, columns), 0); err != nil {
								t.Fatalf("%s, %v, %v, %d zeros: %v", name, s, kinds, count, err)
							}
						}
						if err := same(out["merged"], Floats(floats, rows, columns), 1e-6); err != nil {
							t.Fatalf("merged, %v, %v, %d zeros: %v", s, kinds, count, err)
						}
					})
				}
			}
		}
	}
	f := newFile("a:uint8", "z:uint8", "s:float").constant("w", make([]byte, 40*40), 3, 40, 40).constant("zw", []byte{0}, 3).
		step("m = MatMulInteger(a, w, z, zw)").step("c = Cast:to=1(m)").step("y = Mul(s, c)")
	if got := operatorsOf(t, f.build("y")); got != scaledMul {
		t.Errorf("operators %s, want one", got)
	}
	m := mustLoad(t, f.build("y"))
	for _, c := range m.constants {
		if c.prepared != nil && (c.prepared.bytes == nil && c.prepared.dots == nil || c.prepared.values != nil) {
			t.Error("the weights are not bytes any more")
		}
	}
}

func TestConvInteger(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 26))
	for _, c := range []struct{ channels, filters, groups, zeros int }{{4, tileRows + 3, 1, 1}, {4, 3, 1, 3}, {6, 6, 6, 1}, {6, 2 * tileRows, 2, 2 * tileRows}} {
		_, x := randomBytes(rng, byteKind, c.channels*9*8)
		weights, w := randomBytes(rng, signedKind, c.filters*c.channels/c.groups*9)
		zeroBytes, zeroW := randomBytes(rng, signedKind, c.zeros)
		const zeroX = 100
		want := make([]int64, c.filters*9*8)
		for i := range want {
			filter, row, column := i/72, i/8%9, i%8
			for ch := range c.channels / c.groups {
				channel := filter/(c.filters/c.groups)*(c.channels/c.groups) + ch
				for k := range 9 {
					y, z := row+k/3-1, column+k%3-1
					if y >= 0 && y < 9 && z >= 0 && z < 8 {
						want[i] += (x[(channel*9+y)*8+z] - zeroX) * (w[(filter*(c.channels/c.groups)+ch)*9+k] - zeroW[filter%c.zeros])
					}
				}
			}
		}
		shape := []uint64{uint64(c.filters), uint64(c.channels / c.groups), 3, 3}
		conv := fmt.Sprintf("ConvInteger:pads=1,1,1,1;group=%d", c.groups)
		f := newFile("x:uint8", "z:uint8", "v:int8", "zv:int8", "scale:float").constant("w", weights, 3, shape...).constant("zw", zeroBytes, 3, uint64(c.zeros)).
			step("y = " + conv + "(x, v, z, zv)").step("prepared = " + conv + "(x, w, z, zw)").
			step("m = " + conv + "(x, w, z, zw)").step("c = Cast:to=1(m)").step("merged = Mul(c, scale)")
		out, err := mustLoad(t, f.build("y", "prepared", "merged")).Run(t.Context(), map[string]Tensor{
			"x": Ints(x, 1, c.channels, 9, 8), "z": Ints([]int64{zeroX}), "v": Ints(w, c.filters, c.channels/c.groups, 3, 3), "zv": Ints(zeroW), "scale": Floats([]float32{0.5}),
		})
		if err != nil {
			t.Fatal(err)
		}
		halves := make([]float32, len(want))
		for i, v := range want {
			halves[i] = float32(v) / 2
		}
		for name, want := range map[string]Tensor{"y": Ints(want, 1, c.filters, 9, 8), "prepared": Ints(want, 1, c.filters, 9, 8), "merged": Floats(halves, 1, c.filters, 9, 8)} {
			if err := same(out[name], want, 0); err != nil {
				t.Errorf("%+v, %s: %v", c, name, err)
			}
		}
	}
}

// TestQuantize turns numbers into bytes and back, which must lose no more than
// half a step.
func TestQuantize(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 27))
	m := mustLoad(t, newFile("x:float", "scale:float").constant("zero", []byte{0xf0}, 3).
		step("q, s, z = DynamicQuantizeLinear(x)").step("y = DequantizeLinear(q, s, z)").
		step("p = QuantizeLinear(x, scale, zero)").step("r = DequantizeLinear(p, scale, zero)").build("y", "s", "q", "p", "r"))
	for _, n := range []int{0, 1, 2, 5, 1000, 70000} {
		x := randomFloats(rng, n)
		out, err := m.Run(t.Context(), map[string]Tensor{"x": Floats(x), "scale": Floats([]float32{0.05})})
		if err != nil {
			t.Fatal(err)
		}
		step := float64(out["s"].Floats()[0])
		for i, v := range x {
			if d := math.Abs(float64(out["y"].Floats()[i] - v)); d > step*0.501 {
				t.Fatalf("%d values: %v became %v, with steps of %v", n, v, out["y"].Floats()[i], step)
			}
			if d := math.Abs(float64(out["r"].Floats()[i] - v)); d > 0.0251 {
				t.Fatalf("%v became %v", v, out["r"].Floats()[i])
			}
			if q := out["q"].Ints()[i]; q < 0 || q > 255 {
				t.Fatalf("byte %d", q)
			}
		}
	}
	out, err := m.Run(t.Context(), map[string]Tensor{"x": Floats([]float32{1e9, -1e9}), "scale": Floats([]float32{0.05})})
	if err != nil || !slices.Equal(out["p"].Ints(), []int64{127, -128}) {
		t.Errorf("outside the range: got %v, %v", out["p"].Ints(), err)
	}
	if _, err := m.Run(t.Context(), map[string]Tensor{"x": Floats([]float32{1, float32(math.Inf(1))}), "scale": Floats([]float32{1})}); !errors.Is(err, gonet.ErrValue) {
		t.Errorf("infinity: got %v, want ErrValue", err)
	}
}

// TestBytes checks that 8-bit integers work with operators that take them, and
// with others.
func TestBytes(t *testing.T) {
	m := mustLoad(t, newFile("x:int8:0", "ids:int:0").constant("w", []byte{1, 0xff, 3, 0xfd}, 3, 2, 2).
		step("g = Gather(w, ids)").step("sum = Add(x, x)").step("both = Concat:axis=0(g, w)").step("turned = Transpose(w)").build("g", "sum", "both", "x", "turned"))
	if in := m.Inputs()[0]; !in.Ints {
		t.Error("the input does not take integers")
	}
	out, err := m.Run(t.Context(), map[string]Tensor{"x": Ints([]int64{100, -128}), "ids": Ints([]int64{1})})
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]Tensor{
		"g": Ints([]int64{3, -3}, 1, 2), "sum": Ints([]int64{200, -256}), "both": Ints([]int64{3, -3, 1, -1, 3, -3}, 3, 2), "x": Ints([]int64{100, -128}),
		"turned": Ints([]int64{1, 3, -1, -3}, 2, 2),
	} {
		if err := same(out[name], want, 0); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := m.Run(t.Context(), map[string]Tensor{"x": Ints([]int64{128}), "ids": Ints([]int64{1})}); !errors.Is(err, gonet.ErrValue) {
		t.Errorf("128 as int8: got %v, want ErrValue", err)
	}
}

func TestQuantizedErrors(t *testing.T) {
	inputs := map[string]Tensor{
		"x": Floats(make([]float32, 6), 2, 3), "b": Ints(make([]int64, 6), 2, 3), "c": Ints(make([]int64, 6), 3, 2), "one": Ints([]int64{1}, 1),
		"two": Ints([]int64{1, 2}), "four": Ints(make([]int64, 4)), "s": Floats([]float32{1}), "s2": Floats([]float32{1, 2}), "single": Ints([]int64{1}, []int{}...),
		"image": Ints(make([]int64, 9), 1, 1, 3, 3), "ints": Ints([]int64{0}),
	}
	for step, want := range map[string]error{
		"y = MatMulInteger(b, b)":                 gonet.ErrShape,
		"y = MatMulInteger(x, c)":                 gonet.ErrModel,
		"y = MatMulInteger(b, c, two)":            gonet.ErrShape,
		"y = MatMulInteger(b, c, one, four)":      gonet.ErrShape,
		"y = ConvInteger(image, b)":               gonet.ErrShape,
		"y = ConvInteger(image, image, one, two)": gonet.ErrShape,
		"y = DequantizeLinear(b, s2)":             gonet.ErrShape,
		"y = DequantizeLinear:axis=5(b, s2)":      gonet.ErrShape,
		"y = DequantizeLinear(b, x)":              gonet.ErrUnsupported,
		"y = DequantizeLinear(x, s)":              gonet.ErrModel,
		"y = QuantizeLinear(b, s)":                gonet.ErrModel,
		"y = QuantizeLinear(x, s, ints)":          gonet.ErrUnsupported,
		"y, z, w = DynamicQuantizeLinear(b)":      gonet.ErrModel,
	} {
		m := mustLoad(t, newFile("x:float", "b:uint8", "c:uint8", "one:uint8", "two:uint8", "four:uint8", "s:float", "s2:float", "single:uint8", "image:uint8", "ints:int").step(step).build("y"))
		if _, err := m.Run(t.Context(), inputs); !errors.Is(err, want) {
			t.Errorf("%s: got %v, want %v", step, err, want)
		}
	}
	for _, step := range []string{"y = DequantizeLinear:block_size=2(x, x)", "y = QuantizeLinear:block_size=2(x, x)", "y = QuantizeLinear:output_dtype=5(x, x)"} {
		if _, err := Load(strings.NewReader(string(newFile("x:float").step(step).build("y")))); !errors.Is(err, gonet.ErrUnsupported) {
			t.Errorf("%s: got %v, want ErrUnsupported", step, err)
		}
	}
}

func TestMish(t *testing.T) {
	var x []float32
	for v := -100.0; v <= 100; v += 0.004 {
		x = append(x, float32(v))
	}
	x = append(x, 0, 1e-30, -1e-30, 1e30, -1e30, float32(math.Inf(1)), float32(math.NaN()))
	got := make([]float32, len(x))
	mishList(got, x)
	for i, v := range x[:len(x)-2] {
		e := math.Exp(-math.Abs(float64(v)))
		want := float64(v) * math.Tanh(max(float64(v), 0)+math.Log1p(e))
		if !(math.Abs(float64(got[i])-want) <= 3e-7*max(1, math.Abs(want))) {
			t.Fatalf("Mish of %v = %v, want %v", v, got[i], want)
		}
	}
	if n := len(x); got[n-2] != x[n-2] || got[n-1] == got[n-1] {
		t.Errorf("Mish of infinity and NaN = %v", got[n-2:])
	}
	for n := range 20 {
		part := make([]float32, n)
		if mishList(part, x[24900:24900+n]); !sameBits(part, got[24900:24900+n]) {
			t.Fatalf("different results for a list of %d values", n)
		}
	}

	// As YOLOv4 has it: five steps, and a 1 with more dimensions than x.
	f := newFile("x:float").constant("one", bytesOf([]float32{1}), 1, 1).constant("shape", slices.Concat([]byte{1}, make([]byte, 7), []byte{1}, make([]byte, 7), []byte{1}, make([]byte, 7)), 7, 3).
		step("e = Exp(x)").step("o = Reshape(one, shape)").step("p = Add(o, e)").step("l = Log(p)").step("t = Tanh(l)").step("y = Mul(x, t)")
	if got := operatorsOf(t, f.build("y")); got != "Reshape "+longMish {
		t.Fatalf("operators %s", got)
	}
	in := map[string]Tensor{"x": Floats([]float32{-2, -0.5, 0.5, 2}, 2, 2)}
	merged, err := mustLoad(t, f.build("y")).Run(t.Context(), in)
	if err != nil {
		t.Fatal(err)
	}
	steps, err := mustLoad(t, f.build("y", "e", "p", "l", "t")).Run(t.Context(), in)
	if err != nil {
		t.Fatal(err)
	}
	if err := same(merged["y"], steps["y"], 1e-6); err != nil {
		t.Error(err)
	}
}
