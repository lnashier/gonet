package onnx

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestGeluList(t *testing.T) {
	var x []float32
	for v := -12.0; v <= 12; v += 0.0007 {
		x = append(x, float32(v))
	}
	x = append(x, 0, 1e-30, -1e-30, 1e30, -1e30, math.MaxFloat32, -math.MaxFloat32)
	got := make([]float32, len(x))
	geluList(got, x)
	worst := 0.0
	for i, v := range x {
		want := float64(v) * math.Erfc(-float64(v)/math.Sqrt2) / 2
		off := math.Abs(float64(got[i])-want) / max(1, math.Abs(want))
		if !(off <= 2.5e-7) {
			t.Fatalf("GELU of %v = %v, want %v", v, got[i], want)
		}
		worst = max(worst, off)
	}
	t.Logf("largest error %.1e", worst)

	inf := float32(math.Inf(1))
	special := []float32{inf, -inf, float32(math.NaN())}
	geluList(special, special)
	if special[0] != inf || math.Abs(float64(special[1])) > 1e-7 && !math.IsNaN(float64(special[1])) || special[2] == special[2] {
		t.Errorf("GELU of infinity, -infinity and NaN = %v", special)
	}
	// A value gives the same result at any position.
	for n := range 20 {
		part := make([]float32, n)
		if geluList(part, x[5000:5000+n]); !sameBits(part, got[5000:5000+n]) {
			t.Fatalf("different results for a list of %d values", n)
		}
	}
}

func TestSigmoidList(t *testing.T) {
	var x []float32
	for v := -100.0; v <= 100; v += 0.003 {
		x = append(x, float32(v))
	}
	inf := float32(math.Inf(1))
	x = append(x, 0, float32(math.Copysign(0, -1)), 1e-30, -1e-30, math.MaxFloat32, -math.MaxFloat32, inf, -inf, float32(math.NaN()))
	got := make([]float32, len(x))
	sigmoidList(got, x)
	for i, v := range x {
		want := 1 / (1 + math.Exp(-float64(v)))
		if math.IsNaN(want) != (got[i] != got[i]) || math.Abs(float64(got[i])-want) > 1.5e-7 {
			t.Fatalf("sigmoid of %v = %v, want %v", v, got[i], want)
		}
	}
	for n := range 20 {
		part := make([]float32, n)
		if sigmoidList(part, x[33000:33000+n]); !sameBits(part, got[33000:33000+n]) {
			t.Fatalf("different results for a list of %d values", n)
		}
	}
}

func TestSoftmaxList(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 6))
	for n := 1; n < 300; n += 1 + n/20 {
		for _, scale := range []float32{0.01, 1, 30} {
			x := randomFloats(rng, n)
			for i := range x {
				x[i] *= scale
			}
			if n > 2 {
				x[rng.IntN(n)] = -math.MaxFloat32 // as attention does for words that it must ignore
			}
			got, want := make([]float32, n), make([]float64, n)
			softmaxList(got, x)
			largest, sum := float64(slices.Max(x)), 0.0
			for i, v := range x {
				want[i] = math.Exp(float64(v) - largest)
				sum += want[i]
			}
			for i, v := range got {
				if math.Abs(float64(v)-want[i]/sum) > 3e-7 {
					t.Fatalf("%d values, value %d: got %v, want %v", n, i, v, want[i]/sum)
				}
				if x[i] == -math.MaxFloat32 && v != 0 {
					t.Fatalf("an ignored value became %v", v)
				}
			}
		}
	}
	x := []float32{1, float32(math.NaN()), 2, 3, 4, 5}
	softmaxList(x, x)
	for _, v := range x {
		if v == v {
			t.Fatalf("a list with NaN gives %v", x)
		}
	}
}

// TestLists compares the functions for lists with simple loops, for all lengths
// around the number of values that the assembly versions take, and in place.
func TestLists(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 34))
	for n := range 70 {
		a, b := randomFloats(rng, n), randomFloats(rng, n)
		for name, c := range map[string]struct {
			list func(dst, a, b []float32)
			one  func(a, b float32) float32
		}{
			"add":      {addLists, func(a, b float32) float32 { return a + b }},
			"subtract": {subtractLists, func(a, b float32) float32 { return a - b }},
			"multiply": {multiplyLists, func(a, b float32) float32 { return a * b }},
			"divide":   {divideLists, func(a, b float32) float32 { return a / b }},
			"scale":    {func(dst, a, _ []float32) { scaleList(dst, a, 0.3, 1.7) }, func(a, _ float32) float32 { a -= 0.3; return a * 1.7 }},
		} {
			got := append(make([]float32, n), 7)
			c.list(got, a, b)
			inA, inB := slices.Clone(a), slices.Clone(b)
			c.list(inA, inA, b)
			c.list(inB, a, inB)
			for i := range a {
				if want := c.one(a[i], b[i]); got[i] != want || inA[i] != want || inB[i] != want {
					t.Fatalf("%s, %d values, value %d: got %v, %v and %v, want %v", name, n, i, got[i], inA[i], inB[i], want)
				}
			}
			if got[n] != 7 {
				t.Fatalf("%s, %d values: wrote too many", name, n)
			}
		}
		if n == 0 {
			continue
		}
		if got := largestOf(a); got != slices.Max(a) {
			t.Fatalf("largest of %d values: got %v, want %v", n, got, slices.Max(a))
		}
		for i, v := range a {
			a[i] = 100
			if got := largestOf(a); got != 100 {
				t.Fatalf("largest of %d values at %d: got %v", n, i, got)
			}
			a[i] = float32(math.NaN())
			if got := largestOf(a); got == got {
				t.Fatalf("%d values with NaN at %d: got %v", n, i, got)
			}
			a[i] = v
		}
	}
	if got := largestOf(slices.Repeat([]float32{float32(math.Inf(-1))}, 40)); !math.IsInf(float64(got), -1) {
		t.Errorf("largest of -infinity: got %v", got)
	}
}

func TestNormalizeList(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 7))
	for n := 1; n < 100; n++ {
		x := randomFloats(rng, n)
		mean, variance := 0.0, 0.0
		for _, v := range x {
			mean += float64(v) / float64(n)
		}
		for _, v := range x {
			variance += (float64(v) - mean) * (float64(v) - mean) / float64(n)
		}
		got := make([]float32, n)
		normalizeList(got, x, 1e-5)
		for i, v := range got {
			if want := (float64(x[i]) - mean) / math.Sqrt(variance+1e-5); math.Abs(float64(v)-want) > 1e-5 {
				t.Fatalf("%d values, value %d: got %v, want %v", n, i, v, want)
			}
		}
	}
}

func BenchmarkFunctions(b *testing.B) {
	x := randomFloats(rand.New(rand.NewPCG(1, 8)), 1024)
	y := make([]float32, len(x))
	for name, f := range map[string]func(){
		"gelu":      func() { geluList(y, x) },
		"sigmoid":   func() { sigmoidList(y, x) },
		"softmax":   func() { softmaxList(y, x) },
		"normalize": func() { normalizeList(y, x, 1e-5) },
		"add":       func() { addLists(y, y, x) },
	} {
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				f()
			}
		})
	}
}
