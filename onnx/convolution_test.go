package onnx

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func TestSumProducts(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 20))
	for n := 1; n < 70; n++ {
		for _, count := range []int{1, 2, 4, 9, 15} {
			offsets := make([]int, count)
			for i := range offsets {
				offsets[i] = rng.IntN(100)
			}
			x, weights, dst := randomFloats(rng, 200+imageLanes), randomFloats(rng, count), randomFloats(rng, n+3)
			got := slices.Clone(dst)
			start := dst[0]
			sumProducts(got[:n], n, x, offsets, weights, start)
			for i, v := range dst {
				want := float64(v)
				if i < n {
					want = float64(start)
				}
				for k, offset := range offsets {
					if i < n {
						want += float64(x[offset+i]) * float64(weights[k])
					}
				}
				if math.Abs(float64(got[i])-want) > 1e-5 || i >= n && got[i] != v {
					t.Fatalf("%d values, %d products, value %d: got %v, want %v", n, count, i, got[i], want)
				}
			}
		}
	}
}

func TestLimitList(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 21))
	for n := range 70 {
		x := randomFloats(rng, n+1)
		if n > 0 {
			x[rng.IntN(n)] = float32(math.NaN())
		}
		got := slices.Clone(x)
		limitList(got[:n], got[:n], -0.5, 0.7)
		for i, v := range x {
			want := v
			if i < n {
				want = min(max(v, -0.5), 0.7)
			}
			if got[i] != want && (got[i] == got[i] || want == want) {
				t.Fatalf("%d values, value %d: got %v, want %v", n, i, got[i], want)
			}
		}
	}
}

// TestPreparedConvolution runs convolutions with constant filters of sizes that
// are prepared, in several groups, and with everything that is merged into them.
// With every value as an output, nothing is merged, so the results must be the
// same but for rounding.
func TestPreparedConvolution(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 22))
	for _, c := range []struct {
		channels, filters, groups, size, step int
	}{
		{3, 2*tileRows + 1, 1, 3, 2},
		{40, tileRows, 1, 3, 1},     // more steps than blockDepth
		{5, blockRows + 9, 1, 1, 1}, // more than one block
		{6, 6 * tileRows, 3, 3, 1},
		{6, 3 * (tileRows + 3), 3, 1, 1},
		{6, 6, 2, 3, 1}, // too narrow to be prepared
		{7, 14, 7, 5, 3},
	} {
		w := randomFloats(rng, c.filters*c.channels/c.groups*c.size*c.size)
		variance := randomFloats(rng, c.filters)
		for i, v := range variance {
			variance[i] = v * v
		}
		f := newFile("x:float:0000").constant("w", bytesOf(w), 1, uint64(c.filters), uint64(c.channels/c.groups), uint64(c.size), uint64(c.size)).
			constant("low", bytesOf([]float32{-0.4}), 1).constant("high", bytesOf([]float32{0.6}), 1).constant("v", bytesOf(variance), 1, uint64(c.filters))
		for _, name := range []string{"b", "scale", "offset", "mean"} {
			f.constant(name, bytesOf(randomFloats(rng, c.filters)), 1, uint64(c.filters))
		}
		conv := fmt.Sprintf("a = Conv:group=%d;strides=%d,%[2]d;pads=1,1,1,1(x, w, b)", c.groups, c.step)
		x := map[string]Tensor{"x": Floats(randomFloats(rng, 2*c.channels*13*17), 2, c.channels, 13, 17)}
		for _, after := range [][]string{
			{"y = Identity(a)"},
			{"y = Relu(a)"},
			{"y = Clip(a, low, high)"},
			{"y = Clip(a, , high)"},
			{"y = BatchNormalization(a, scale, offset, mean, v)"},
			{"n = BatchNormalization(a, scale, offset, mean, v)", "y = Relu(n)"},
		} {
			g := &file{graph: slices.Clone(f.graph)}
			g.step(conv)
			names := []string{"y", "a"}
			for _, step := range after {
				g.step(step)
			}
			if len(after) == 2 {
				names = append(names, "n")
			}
			merged, steps := g.build("y"), g.build(names...)
			if got := operatorsOf(t, merged); got != "Conv" && after[0] != "y = Identity(a)" {
				t.Fatalf("%v: operators %s, want one Conv", after, got)
			}
			var got, want map[string]Tensor
			for _, cores := range []int{1, 5} {
				withCores(cores, func() {
					out, err := mustLoad(t, merged).Run(t.Context(), x)
					if err != nil {
						t.Fatal(err)
					}
					if got != nil && !sameBits(out["y"].Floats(), got["y"].Floats()) {
						t.Fatalf("%+v, %v: different result on %d cores", c, after, cores)
					}
					got = out
				})
			}
			want, err := mustLoad(t, steps).Run(t.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			if err := same(got["y"], want["y"], 2e-4); err != nil {
				t.Fatalf("%+v, %v: %v", c, after, err)
			}
			// The first step alone against the definition.
			checkConvolution(t, x["x"], Floats(w, c.filters, c.channels/c.groups, c.size, c.size), want["a"], constantOf(t, f, "b"), c.groups, c.step)
		}
	}
}

func constantOf(t *testing.T, f *file, name string) []float32 {
	t.Helper()
	m := mustLoad(t, (&file{graph: slices.Clone(f.graph)}).step("unused = Relu(x)").build(name))
	return m.constants[m.outputAt[0]].floats
}

// checkConvolution computes some values of a result one by one, with one empty
// point around the image.
func checkConvolution(t *testing.T, x, w, got Tensor, offsets []float32, groups, step int) {
	t.Helper()
	height, width, size := x.shape[2], x.shape[3], w.shape[2]
	rows, columns := (height+2-size)/step+1, (width+2-size)/step+1
	if !slices.Equal(got.shape, []int{2, w.shape[0], rows, columns}) {
		t.Fatalf("shape %v", got.shape)
	}
	for i := 0; i < len(got.floats); i += 7 {
		column, row, filter, image := i%columns, i/columns%rows, i/(columns*rows)%w.shape[0], i/(columns*rows*w.shape[0])
		sum := float64(offsets[filter])
		for c := range w.shape[1] {
			channel := filter/(w.shape[0]/groups)*w.shape[1] + c
			for k := range size * size {
				y, z := row*step+k/size-1, column*step+k%size-1
				if y >= 0 && y < height && z >= 0 && z < width {
					sum += float64(x.floats[((image*x.shape[1]+channel)*height+y)*width+z]) * float64(w.floats[(filter*w.shape[1]+c)*size*size+k])
				}
			}
		}
		if math.Abs(float64(got.floats[i])-sum) > 1e-4 {
			t.Fatalf("value %d is %v, want %v", i, got.floats[i], sum)
		}
	}
}

// TestKeepConvolution checks when steps after a convolution must stay.
func TestKeepConvolution(t *testing.T) {
	w := bytesOf(make([]float32, 9))
	for steps, want := range map[string]string{
		"a = Conv(x, w)|y = Clip(a, x)":                                               "Conv Clip", // not a constant
		"a = Conv(x, w)|y = Clip(a, two, one)":                                        "Conv Clip", // the range is empty
		"a = Conv(x, w)|y = Clip(one, a)":                                             "Conv Clip",
		"a = Conv(x, w)|b = Relu(a)|y = Add(a, b)":                                    "Conv Relu Add",
		"a = Conv(x, x)|y = BatchNormalization(a, one, one, one, one)":                "Conv BatchNormalization",
		"a = Conv(x, w)|y = BatchNormalization(a, one, one, x, one)":                  "Conv BatchNormalization",
		"a = Conv(x, w)|b = BatchNormalization(a, one, one, one, one)|y = Conv(b, w)": "Conv BatchNormalization Conv",
	} {
		f := newFile("x:float").constant("w", w, 1, 1, 1, 3, 3).constant("one", bytesOf([]float32{1}), 1, 1).constant("two", bytesOf([]float32{2}), 1, 1)
		for _, step := range strings.Split(steps, "|") {
			f.step(step)
		}
		if got := operatorsOf(t, f.build("y")); got != want {
			t.Errorf("%s: got %s, want %s", steps, got, want)
		}
	}
}

// TestSumRows checks four rows at once, whose last values the next rows replace.
func TestSumRows(t *testing.T) {
	if !useVectors {
		t.Skip("there is no assembly version")
	}
	rng := rand.New(rand.NewPCG(1, 35))
	for width := 1; width < 70; width++ {
		for _, count := range []int{1, 2, 3, 9, 25} {
			n, step := roundUp(width, imageLanes), width+rng.IntN(50)
			offsets := make([]int, count)
			for i := range offsets {
				offsets[i] = rng.IntN(100)
			}
			offsets[0] = 100
			x, weights := randomFloats(rng, 100+3*step+n), randomFloats(rng, count)
			got := make([]float32, 3*width+n)
			sumRowsVector(&got[0], &x[0], n, width, step, &offsets[0], &weights[0], count, 0.5)
			for i, v := range got[:4*width] {
				want := 0.5
				for k, offset := range offsets {
					want += float64(x[offset+i/width*step+i%width]) * float64(weights[k])
				}
				if math.Abs(float64(v)-want) > 1e-5 {
					t.Fatalf("width %d, %d products, value %d: got %v, want %v", width, count, i, v, want)
				}
			}
		}
	}
}

// TestOnePoint compares images with a single point with larger ones, whose first
// point must have the same result.
func TestOnePoint(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 33))
	for _, c := range [][3]int{{30, 700, 1}, {48, 20, 2}, {13, 5, 1}} {
		filters, depth, groups := c[0], c[1], c[2]
		f := newFile("x:float").constant("w", bytesOf(randomFloats(rng, filters*depth)), 1, uint64(filters), uint64(depth), 1, 1).
			constant("b", bytesOf(randomFloats(rng, filters)), 1, uint64(filters))
		m := mustLoad(t, f.step(fmt.Sprintf("a = Conv:group=%d(x, w, b)", groups)).step("y = Relu(a)").build("y"))
		channels := 2 * groups * depth
		x := randomFloats(rng, channels)
		wide := make([]float32, 0, channels*20)
		for _, v := range x {
			wide = append(append(wide, v), randomFloats(rng, 19)...)
		}
		got, err := m.Run(t.Context(), map[string]Tensor{"x": Floats(x, 2, groups*depth, 1, 1)})
		if err != nil {
			t.Fatal(err)
		}
		want, err := m.Run(t.Context(), map[string]Tensor{"x": Floats(wide, 2, groups*depth, 4, 5)})
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range got["y"].Floats() {
			if w := want["y"].Floats()[i*20]; math.Abs(float64(v-w)) > 2e-4 {
				t.Fatalf("%v, value %d: got %v, want %v", c, i, v, w)
			}
		}
	}
}

func TestSplitPairs(t *testing.T) {
	for n := range 70 {
		src := randomFloats(rand.New(rand.NewPCG(1, 31)), n)
		a, b := make([]float32, n+2), make([]float32, n+2)
		splitPairs(a, b, src)
		for i, v := range src {
			if got := [2][]float32{a, b}[i%2][i/2]; got != v {
				t.Fatalf("%d values, value %d: got %v, want %v", n, i, got, v)
			}
		}
		if a[(n+1)/2] != 0 || b[n/2] != 0 {
			t.Fatalf("%d values: wrote too many", n)
		}
	}
}

// BenchmarkConvolution measures layers as models for images have them. The
// numbers are the filters, the channels that each one sees, the size of the
// filters, the step, and the size of the image.
func BenchmarkConvolution(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 32))
	for _, c := range [][5]int{
		{32, 3, 3, 2, 224}, {32, 32, 3, 2, 112}, {64, 64, 3, 1, 56},
		{192, 64, 1, 1, 28}, {96, 192, 1, 1, 14}, {512, 128, 1, 1, 7}, {1280, 960, 1, 1, 1},
		{96, 1, 3, 1, 56}, {192, 1, 5, 2, 28}, {192, 1, 3, 1, 14}, {512, 1, 5, 1, 7},
	} {
		filters, depth, size, step, image := c[0], c[1], c[2], c[3], c[4]
		groups := 1
		if depth == 1 {
			groups = filters
		}
		w, x := randomFloats(rng, filters*depth*size*size), Floats(randomFloats(rng, groups*depth*image*image), 1, groups*depth, image, image)
		m := mustLoad(b, newFile("x:float").constant("w", bytesOf(w), 1, uint64(filters), uint64(depth), uint64(size), uint64(size)).
			step(fmt.Sprintf("y = Conv:group=%d;strides=%d,%[2]d;pads=%d,%[3]d,%[3]d,%[3]d(x, w)", groups, step, size/2)).build("y"))
		b.Run(fmt.Sprintf("%d,%d,%d,%d,%d", filters, depth, size, step, image), func(b *testing.B) {
			points := 0
			for b.Loop() {
				out, err := m.steps[0].run([]*Tensor{&x, m.constants[m.steps[0].inputs[1]]})
				if err != nil {
					b.Fatal(err)
				}
				points = len(out[0].floats)
				out[0].release() // as in a model, where the memory is used again
			}
			b.ReportMetric(float64(points*depth*size*size)*float64(b.N)/float64(b.Elapsed().Nanoseconds()), "products/ns")
		})
	}
}
