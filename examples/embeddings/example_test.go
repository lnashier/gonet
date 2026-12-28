package main

import (
	"slices"
	"testing"
)

func TestDifference(t *testing.T) {
	want := []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x40} // 1 and 2
	if d, err := difference([]float32{1, 1.5}, want); err != nil || d != 0.25 {
		t.Errorf("got %v, %v, want 0.25", d, err)
	}
	nan := []float32{1, 0}
	nan[1] /= nan[1]
	for _, got := range [][]float32{{1}, nan} {
		if _, err := difference(got, want); err == nil {
			t.Errorf("no error for %v", got)
		}
	}
	if _, err := difference([]float32{0}, slices.Repeat([]byte{0}, 4)); err == nil {
		t.Error("no error for a result of zeros")
	}
}
