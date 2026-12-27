package main

import "testing"

func TestCaught(t *testing.T) {
	scores := []float64{0.1, 0.9, 0.5, 0.7}
	frauds := []bool{true, true, true, false}
	for n, want := range []int{0, 1, 1, 2, 3, 3} {
		if got := caught(scores, frauds, n); got != want {
			t.Errorf("top %d: %d, want %d", n, got, want)
		}
	}
}
