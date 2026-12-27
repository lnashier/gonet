package gonet

import (
	"math"
	"slices"
	"testing"
)

func TestOneHot(t *testing.T) {
	if got, want := OneHot(1, 3), []float64{0, 1, 0}; !slices.Equal(got, want) {
		t.Errorf("OneHot(1, 3) = %v, want %v", got, want)
	}
	for _, class := range []int{-1, 3} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("OneHot(%d, 3) did not panic", class)
				}
			}()
			OneHot(class, 3)
		}()
	}
}

func TestArgmax(t *testing.T) {
	tests := []struct {
		values []float64
		want   int
	}{
		{nil, -1},
		{[]float64{5}, 0},
		{[]float64{1, 3, 2}, 1},
		{[]float64{-3, -1, -2}, 1},
		{[]float64{2, 7, 7}, 1},
		{[]float64{math.Inf(-1)}, 0},
	}
	for _, tt := range tests {
		if got := Argmax(tt.values); got != tt.want {
			t.Errorf("Argmax(%v) = %d, want %d", tt.values, got, tt.want)
		}
	}
}
