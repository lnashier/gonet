package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
)

func randomFloats(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return v
}

// withCores runs f with the given number of cores.
func withCores(n int, f func()) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(n))
	f()
}

func sameBits(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
}

// TestMultiplyTile compares the assembly and Go versions with a simple loop, and
// checks that they write only where they should.
func TestMultiplyTile(t *testing.T) {
	versions := map[string]func([]float32, int, []float32, []float32, int){"used": multiplyTile, "Go": multiplyTileGo}
	rng := rand.New(rand.NewPCG(1, 1))
	for name, f := range versions {
		for _, depth := range []int{0, 1, 2, 3, 7, 64, 300} {
			for _, stride := range []int{tileColumns, tileColumns + 5} {
				a, b := randomFloats(rng, depth*tileRows), randomFloats(rng, depth*tileColumns)
				got := randomFloats(rng, tileRows*stride)
				before := slices.Clone(got)
				f(got, stride, a, b, depth)
				for i, v := range got {
					r, c := i/stride, i%stride
					want, size := float64(before[i]), 1.0
					for k := 0; k < depth && c < tileColumns; k++ {
						x := float64(a[k*tileRows+r]) * float64(b[k*tileColumns+c])
						want += x
						size += math.Abs(x)
					}
					if limit := size * 1e-6; math.Abs(float64(v)-want) > limit || c >= tileColumns && v != before[i] {
						t.Fatalf("%s, depth %d, stride %d, row %d, column %d: got %v, want %v", name, depth, stride, r, c, v, want)
					}
				}
			}
		}
	}
}

func TestMatMul(t *testing.T) {
	// So few that several batches do not always fit at once.
	defer func(n int) { maxStrips = n }(maxStrips)
	maxStrips = 1 << 12

	rng := rand.New(rand.NewPCG(1, 2))
	for _, s := range [][2][]int{
		{{1, 1}, {1, 1}},
		{{3, 4}, {4, 5}},
		{{tileRows, 9}, {9, tileColumns}},
		{{2*tileRows + 1, 40}, {40, 3*tileColumns + 1}},
		{{2*tileRows - 1, blockDepth + 3}, {blockDepth + 3, 2*tileColumns - 1}},
		{{3, maxDepth + 5}, {maxDepth + 5, 20}},
		{{blockRows + 9, 20}, {20, 70}}, // more than one block
		{{130, 200}, {200, 190}},        // enough for several cores
		{{300}, {300, 40}},
		{{1, 700}, {700, 75}},
		{{40, 300}, {300}},
		{{300}, {300}},
		{{2, 3, 30, 20}, {20, 33}},
		{{2, 3, 30, 20}, {2, 3, 20, 33}},
		{{2, 1, 30, 20}, {3, 20, 33}},
		{{30, 20}, {2, 3, 20, 33}},
		{{200, 2, 3}, {200, 3, 2}}, // small ones
		{{4, 0, 3}, {3, 5}},
		{{4, 0}, {0, 5}},
	} {
		t.Run(fmt.Sprint(s[0], s[1]), func(t *testing.T) {
			a, b := Floats(randomFloats(rng, product(s[0])), s[0]...), Floats(randomFloats(rng, product(s[1])), s[1]...)
			var first *Tensor
			for _, cores := range []int{1, 2, 7} {
				for _, b := range []*Tensor{&b, prepare(&b)} {
					if b == nil {
						continue
					}
					var got *Tensor
					var err error
					withCores(cores, func() { got, err = matMul(&a, b) })
					if err != nil {
						t.Fatal(err)
					}
					if first == nil {
						first = got
					}
					if !slices.Equal(got.shape, first.shape) || b.prepared == nil && !sameBits(got.floats, first.floats) {
						t.Fatalf("different result on %d cores", cores)
					}
					if i := differs(got.floats, first.floats, 1e-4); i >= 0 {
						t.Fatalf("value %d with prepared weights: got %v, want %v", i, got.floats[i], first.floats[i])
					}
				}
			}
			if i := differs(first.floats, slowMatMul(t, &a, &b), 1e-4); i >= 0 {
				t.Fatalf("value %d is wrong: %v", i, first.floats[i])
			}
		})
	}
}

// differs returns the first position with a difference above limit, or -1.
func differs(a, b []float32, limit float64) int {
	if len(a) != len(b) {
		return 0
	}
	for i := range a {
		if !(math.Abs(float64(a[i])-float64(b[i])) <= limit) {
			return i
		}
	}
	return -1
}

// slowMatMul computes each value by itself.
func slowMatMul(t *testing.T, a, b *Tensor) []float32 {
	as, bs := a.shape, b.shape
	if len(as) == 1 {
		as = []int{1, as[0]}
	}
	if len(bs) == 1 {
		bs = []int{bs[0], 1}
	}
	rows, inner, columns := as[len(as)-2], as[len(as)-1], bs[len(bs)-1]
	p, err := pair(as[:len(as)-2], bs[:len(bs)-2])
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, product(p.shape)*rows*columns)
	p.each(func(o, i, j int) {
		for r := range rows {
			for c := range columns {
				sum := 0.0
				for k := range inner {
					sum += float64(a.floats[(i*rows+r)*inner+k]) * float64(b.floats[(j*inner+k)*columns+c])
				}
				out[(o*rows+r)*columns+c] = float32(sum)
			}
		}
	})
	return out
}

func bytesOf(values []float32) []byte {
	var data []byte
	for _, v := range values {
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
	}
	return data
}

// TestPrepareWeights checks that a model keeps weights only in the forms that it
// needs, and that the result stays the same.
func TestPrepareWeights(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 3))
	w, v := randomFloats(rng, 40*40), randomFloats(rng, 40*40)
	f := newFile("x:float:00").constant("w", bytesOf(w), 1, 40, 40).constant("v", bytesOf(v), 1, 40, 40).
		step("a = MatMul(x, w)").step("b = MatMul(a, w)").step("c = Gemm:transB=1(b, w)").step("d = MatMul(c, v)").step("y = Add(d, v)")
	m := mustLoad(t, f.build("y"))
	prepared, plain := 0, 0
	for _, c := range m.constants {
		if c.prepared != nil {
			prepared++
		} else {
			plain++
		}
	}
	if prepared != 3 || plain != 1 {
		t.Errorf("got %d prepared and %d plain weights, want w, w transposed and v prepared, and v plain", prepared, plain)
	}

	x, tw, tv := Floats(randomFloats(rng, 40*40), 40, 40), Floats(w, 40, 40), Floats(v, 40, 40)
	want := &x
	turned := permute(&tw, []int{1, 0})
	for _, by := range []*Tensor{&tw, &tw, turned, &tv} {
		var err error
		if want, err = matMul(want, by); err != nil {
			t.Fatal(err)
		}
	}
	got, err := m.Run(t.Context(), map[string]Tensor{"x": x})
	if err != nil {
		t.Fatal(err)
	}
	for i := range v {
		want.floats[i] += v[i]
	}
	y := got["y"].Floats()
	for i := range y {
		if math.Abs(float64(y[i]-want.floats[i])) > 1e-4*(1+math.Abs(float64(want.floats[i]))) {
			t.Fatalf("value %d: got %v, want %v", i, y[i], want.floats[i])
		}
	}
}

// TestRunOnCores checks that a model gives the same result to the last bit on
// any number of cores.
func TestRunOnCores(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 4))
	const n = 192
	m := mustLoad(t, newFile("x:float:00").constant("w", bytesOf(randomFloats(rng, n*n)), 1, n, n).
		constant("s", bytesOf(randomFloats(rng, n)), 1, n).
		step("a = MatMul(x, w)").step("b = LayerNormalization(a, s)").step("c = Softmax(b)").step("d = Erf(b)").
		step("e = Mul(c, d)").step("f = MatMul(e, b)").step("y = Add(f, s)").build("y"))
	x := Floats(randomFloats(rng, n*n), n, n)
	var want []float32
	for _, cores := range []int{1, 2, 3, 8} {
		withCores(cores, func() {
			out, err := m.Run(t.Context(), map[string]Tensor{"x": x})
			if err != nil {
				t.Fatal(err)
			}
			if want == nil {
				want = out["y"].Floats()
			} else if !sameBits(out["y"].Floats(), want) {
				t.Errorf("different result on %d cores", cores)
			}
		})
	}
}

func BenchmarkMatMul(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 5))
	for _, s := range [][3]int{{8, 32, 8}, {16, 384, 384}, {128, 1536, 384}} {
		x, y := Floats(randomFloats(rng, s[0]*s[1]), s[0], s[1]), Floats(randomFloats(rng, s[1]*s[2]), s[1], s[2])
		run := func(name string, y *Tensor) {
			if y == nil {
				return
			}
			b.Run(fmt.Sprintf("%dx%dx%d/%s", s[0], s[1], s[2], name), func(b *testing.B) {
				for b.Loop() {
					if _, err := matMul(&x, y); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
		run("plain", &y)
		run("prepared", prepare(&y))
	}
}
