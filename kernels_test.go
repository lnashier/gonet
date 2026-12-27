package gonet

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestKernels checks that the assembly and the Go versions give the same
// results to the last bit, and write only where they should.
func TestKernels(t *testing.T) {
	if !useVectors {
		t.Skip("this computer uses the Go versions")
	}
	rng := rand.New(rand.NewPCG(1, 1))
	random := func(n int) []float64 {
		v := make([]float64, n)
		for i := range v {
			// Very different sizes make differences in rounding visible.
			v[i] = rng.NormFloat64() * math.Pow(10, float64(rng.IntN(9)-4))
		}
		return v
	}
	same := func(a, b []float64) bool {
		return slices.EqualFunc(a, b, func(x, y float64) bool { return math.Float64bits(x) == math.Float64bits(y) })
	}
	for n := range 40 {
		x := random(n)
		for rows := range 20 {
			weights := random(rows * n)
			got := random(rows + 1)
			want := slices.Clone(got)
			for i := range rows {
				want[i] = dot(weights[i*n:(i+1)*n], x)
			}
			if sumRows(got[:rows], weights, x); !same(got, want) {
				t.Fatalf("sumRows with %d rows of %d values: got %v, want %v", rows, n, got, want)
			}
		}

		got := random(n + 1)
		want := slices.Clone(got)
		scales := [4]float64(random(4))
		xs := [][]float64{random(n), random(n), random(n), random(n)}
		for i, x := range xs {
			addScaled(want[:n], scales[i], x)
		}
		if addFour(got[:n], &scales, xs[0], xs[1], xs[2], xs[3]); !same(got, want) {
			t.Fatalf("addFour with %d values: got %v, want %v", n, got, want)
		}
	}
}
