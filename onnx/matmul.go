package onnx

import (
	"fmt"
	"slices"

	"github.com/lnashier/gonet"
)

// matMul multiplies matrices as ONNX and NumPy do: the last two dimensions are
// the matrices, and those before are batches, which are repeated if needed.
func matMul(a, b *Tensor) (*Tensor, error) {
	for _, t := range []*Tensor{a, b} {
		if err := want(t, floatKind); err != nil {
			return nil, err
		}
		if len(t.shape) == 0 {
			return nil, fmt.Errorf("%w: a single number", gonet.ErrShape)
		}
	}
	// A list counts as a matrix with one row, or on the right with one column.
	as, bs := a.shape, b.shape
	if len(as) == 1 {
		as = []int{1, as[0]}
	}
	if len(bs) == 1 {
		bs = []int{bs[0], 1}
	}
	rows, inner := as[len(as)-2], as[len(as)-1]
	columns := bs[len(bs)-1]
	if bs[len(bs)-2] != inner {
		return nil, fmt.Errorf("%w: matrices of shape %v and %v", gonet.ErrShape, a.shape, b.shape)
	}
	batches, err := pair(as[:len(as)-2], bs[:len(bs)-2])
	if err != nil {
		return nil, err
	}

	out, err := newTensor(floatKind, append(slices.Clone(batches.shape), rows, columns))
	if err != nil {
		return nil, err
	}
	if len(out.floats) > 0 {
		batches.each(func(o, i, j int) {
			multiply(out.floats[o*rows*columns:][:rows*columns], a.floats[i*rows*inner:][:rows*inner],
				b.floats[j*inner*columns:][:inner*columns], rows, inner, columns)
		})
	}
	if len(a.shape) == 1 {
		out.shape = slices.Delete(out.shape, len(out.shape)-2, len(out.shape)-1)
	}
	if len(b.shape) == 1 {
		out.shape = out.shape[:len(out.shape)-1]
	}
	return out, nil
}

// multiply adds the product of a, with rows x inner values, and b, with inner x
// columns values, to dst.
func multiply(dst, a, b []float32, rows, inner, columns int) {
	for i := range rows {
		to := dst[i*columns:][:columns]
		for k, v := range a[i*inner:][:inner] {
			from := b[k*columns:][:columns]
			for j, w := range from {
				to[j] += v * w
			}
		}
	}
}
