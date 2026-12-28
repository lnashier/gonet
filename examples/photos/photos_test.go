package main

import (
	"math"
	"testing"
)

func TestDifference(t *testing.T) {
	if d, err := difference([]float32{1, 1.5}, []float32{1, 2}); err != nil || d != 0.25 {
		t.Errorf("got %v, %v, want 0.25", d, err)
	}
	nan := float32(math.NaN())
	for _, c := range [][2][]float32{{{1}, {1, 2}}, {{nan, 1}, {1, 1}}, {{0}, {0}}} {
		if _, err := difference(c[0], c[1]); err == nil {
			t.Errorf("no error for %v", c)
		}
	}
}
