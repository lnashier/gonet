package main

import (
	"math"
	"testing"
)

func TestAveragePrecision(t *testing.T) {
	tests := []struct {
		name   string
		scores []float64
		frauds []bool
		want   float64
	}{
		{"perfect", []float64{0.1, 0.9, 0.8, 0.2}, []bool{false, true, true, false}, 1},
		{"worst", []float64{0.9, 0.8, 0.1}, []bool{false, false, true}, 1.0 / 3},
		// The frauds are first and third: (1/1 + 2/3) / 2.
		{"mixed", []float64{0.1, 0.4, 0.35, 0.8}, []bool{false, false, true, true}, (1 + 2.0/3) / 2},
		// All the same score is one step, with one fraud among four.
		{"all equal", []float64{0.5, 0.5, 0.5, 0.5}, []bool{true, false, false, false}, 0.25},
		// One fraud first; the other shares its score with a normal one.
		{"some equal", []float64{0.9, 0.5, 0.5}, []bool{true, false, true}, (1 + 2.0/3) / 2},
		{"no frauds", []float64{0.9, 0.5}, []bool{false, false}, 0},
		{"empty", nil, nil, 0},
	}
	for _, tt := range tests {
		if got := averagePrecision(tt.scores, tt.frauds); math.Abs(got-tt.want) > 1e-12 {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestCaught(t *testing.T) {
	scores := []float64{0.1, 0.9, 0.5, 0.7}
	frauds := []bool{true, true, true, false}
	for n, want := range []int{0, 1, 1, 2, 3, 3} {
		if got := caught(scores, frauds, n); got != want {
			t.Errorf("top %d: %d, want %d", n, got, want)
		}
	}
}
