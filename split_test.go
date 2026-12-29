package gonet

import (
	"errors"
	"math"
	"slices"
	"testing"
)

func TestSplit(t *testing.T) {
	samples := make([]int, 103)
	for i := range samples {
		samples[i] = i
	}
	original := slices.Clone(samples)
	training, validation, test, err := Split(samples, 0.2, 0.1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(training) != 72 || len(validation) != 21 || len(test) != 10 {
		t.Errorf("got %d, %d and %d samples, want 72, 21 and 10", len(training), len(validation), len(test))
	}
	all := slices.Concat(training, validation, test)
	if slices.IsSorted(all) {
		t.Error("the samples are still in order")
	}
	slices.Sort(all)
	if !slices.Equal(all, original) {
		t.Error("samples are lost or occur twice")
	}
	if !slices.Equal(samples, original) {
		t.Error("Split changed its input")
	}
	again, _, _, _ := Split(samples, 0.2, 0.1, 1)
	other, _, _, _ := Split(samples, 0.2, 0.1, 2)
	if !slices.Equal(training, again) || slices.Equal(training, other) {
		t.Error("the split does not depend on the seed only")
	}

	// Appending to a part must not change the next.
	first := validation[0]
	_ = append(training, -1)
	if validation[0] != first {
		t.Error("the parts share memory")
	}
}

// If the result changed, saved networks would be tested on samples that they
// were trained on.
func TestSplitStaysTheSame(t *testing.T) {
	training, validation, test, err := Split([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 0.2, 0.2, 1)
	if err != nil || !slices.Equal(training, []int{4, 2, 3, 6, 9, 1}) || !slices.Equal(validation, []int{8, 0}) || !slices.Equal(test, []int{5, 7}) {
		t.Errorf("got %v, %v, %v (err %v)", training, validation, test, err)
	}
}

func TestSplitShares(t *testing.T) {
	if training, validation, test, err := Split([]string{"a"}, 0, 0, 1); err != nil || len(training) != 1 || len(validation) != 0 || len(test) != 0 {
		t.Errorf("only training: got %v, %v, %v, %v", training, validation, test, err)
	}
	for name, tt := range map[string]struct {
		samples          int
		validation, test float64
		seed             uint64
		want             error
	}{
		"no seed":          {10, 0.2, 0.2, 0, ErrConfig},
		"negative":         {10, -0.1, 0.2, 1, ErrConfig},
		"nothing left":     {10, 0.5, 0.5, 1, ErrConfig},
		"NaN":              {10, math.NaN(), 0.2, 1, ErrConfig},
		"no samples":       {0, 0, 0, 1, ErrShape},
		"empty validation": {4, 0.1, 0.25, 1, ErrShape},
		"empty test":       {4, 0.25, 0.1, 1, ErrShape},
		"empty training":   {2, 0.49, 0.5, 1, ErrShape},
	} {
		if training, _, _, err := Split(make([]int, tt.samples), tt.validation, tt.test, tt.seed); !errors.Is(err, tt.want) || training != nil {
			t.Errorf("%s: got %v, want %v", name, err, tt.want)
		}
	}
}
