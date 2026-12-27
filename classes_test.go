package gonet

import (
	"errors"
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

func TestBalancedWeights(t *testing.T) {
	for _, tt := range []struct {
		targets [][]float64
		want    []float64
	}{
		{[][]float64{{0}, {0}, {1}, {0}}, []float64{2.0 / 3, 2.0 / 3, 2, 2.0 / 3}},
		// Class 1 of 3 does not occur, so only two share the weight.
		{[][]float64{OneHot(0, 3), OneHot(2, 3), OneHot(2, 3), OneHot(2, 3)}, []float64{2, 2.0 / 3, 2.0 / 3, 2.0 / 3}},
		{[][]float64{{1}, {1}}, []float64{1, 1}},
	} {
		if got, err := BalancedWeights(tt.targets); err != nil || !near(got, tt.want) {
			t.Errorf("%v: got %v, %v, want %v", tt.targets, got, err, tt.want)
		}
	}
	for name, tt := range map[string]struct {
		targets [][]float64
		want    error
	}{
		"no targets":        {nil, ErrShape},
		"no values":         {[][]float64{{}}, ErrShape},
		"different lengths": {[][]float64{{1}, {1, 0}}, ErrShape},
		"a number":          {[][]float64{{0.5}}, ErrValue},
		"two classes":       {[][]float64{{1, 1}}, ErrValue},
		"no class":          {[][]float64{{0, 0}}, ErrValue},
	} {
		if got, err := BalancedWeights(tt.targets); !errors.Is(err, tt.want) || got != nil {
			t.Errorf("%s: got %v, %v, want %v", name, got, err, tt.want)
		}
	}
}
