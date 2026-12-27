package gonet

import (
	"fmt"
	"math"
	"slices"
)

// Scaling turns each value x of an input or target into
// (x - Offsets[i]) / Scales[i], so that values with very different ranges count
// equally. It is saved with the network. The zero value changes nothing.
type Scaling struct {
	Offsets []float64
	Scales  []float64
}

// Standardize returns the scaling that gives each column of data, which holds
// inputs or targets, a mean of 0 and a standard deviation of 1. A column that
// is constant becomes 0, but values that differ from it later are not scaled
// down. Leave such columns out.
//
// Use only training data: a scaling that has seen validation or test data makes
// results on them look better than they are.
func Standardize(data [][]float64) (Scaling, error) {
	if len(data) == 0 || len(data[0]) == 0 {
		return Scaling{}, fmt.Errorf("gonet: standardize: %w: no values", ErrShape)
	}
	columns := len(data[0])
	means := make([]float64, columns)
	squares := make([]float64, columns) // sums of squared distances to the mean
	for i, row := range data {
		if len(row) != columns {
			return Scaling{}, fmt.Errorf("gonet: standardize: row %d: %w: got %d values, want %d",
				i, ErrShape, len(row), columns)
		}
		for j, x := range row {
			if !finite(x) {
				return Scaling{}, fmt.Errorf("gonet: standardize: row %d: %w: value %d is %v", i, ErrValue, j, x)
			}
			// Welford's method stays accurate when the mean is large compared
			// to the differences.
			delta := x - means[j]
			means[j] += delta / float64(i+1)
			squares[j] += delta * (x - means[j])
		}
	}

	s := Scaling{Offsets: means, Scales: squares}
	for j := range columns {
		s.Scales[j] = math.Sqrt(squares[j] / float64(len(data)))
		if s.Scales[j] == 0 {
			s.Scales[j] = 1
		}
		if !finite(s.Offsets[j]) || !finite(s.Scales[j]) {
			return Scaling{}, fmt.Errorf("gonet: standardize: %w: value %d has too large a range", ErrValue, j)
		}
	}
	return s, nil
}

func (s Scaling) isZero() bool {
	return len(s.Offsets) == 0 && len(s.Scales) == 0
}

// check returns an error if the scaling is not zero and does not fit size
// values. The name is the scaling's field in Config.
func (s Scaling) check(name string, size int) error {
	if s.isZero() {
		return nil
	}
	if len(s.Offsets) != size || len(s.Scales) != size {
		return fmt.Errorf("%w: %s has %d offsets and %d scales, want %d of each",
			ErrConfig, name, len(s.Offsets), len(s.Scales), size)
	}
	for i := range size {
		if !finite(s.Offsets[i]) {
			return fmt.Errorf("%w: %s offset %d is %v", ErrConfig, name, i, s.Offsets[i])
		}
		if !(s.Scales[i] > 0) || !finite(s.Scales[i]) {
			return fmt.Errorf("%w: %s scale %d is %v, must be positive", ErrConfig, name, i, s.Scales[i])
		}
	}
	return nil
}

func (s Scaling) clone() Scaling {
	return Scaling{Offsets: slices.Clone(s.Offsets), Scales: slices.Clone(s.Scales)}
}

// apply writes the scaled values to dst. The scaling must not be zero.
func (s Scaling) apply(dst, values []float64) {
	for i, x := range values {
		dst[i] = (x - s.Offsets[i]) / s.Scales[i]
	}
}

// revert undoes apply, in place. The scaling must not be zero.
func (s Scaling) revert(values []float64) {
	for i, y := range values {
		values[i] = y*s.Scales[i] + s.Offsets[i]
	}
}

// checkValues returns an error if any of the values is not finite, before or
// after scaling.
func (s Scaling) checkValues(values []float64) error {
	for i, x := range values {
		if !finite(x) {
			return fmt.Errorf("%w: value %d is %v", ErrValue, i, x)
		}
	}
	if s.isZero() {
		return nil
	}
	for i, x := range values {
		if !finite((x - s.Offsets[i]) / s.Scales[i]) {
			return fmt.Errorf("%w: value %d is %v, too large after scaling", ErrValue, i, x)
		}
	}
	return nil
}
