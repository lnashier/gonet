package onnx

import (
	"fmt"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// split cuts a tensor into pieces along one dimension.
func split(n *onnxfile.Node, opset int) (operator, error) {
	axis, count := n.Int("axis", 0), len(n.Outputs)
	if number := n.Int("num_outputs", count); number != count || count == 0 {
		return nil, fmt.Errorf("%d outputs, want %d", count, number)
	}
	var fixed []int64 // before version 13, the sizes were an attribute
	if a := n.Attributes["split"]; a != nil {
		for _, v := range a.Ints {
			fixed = append(fixed, int64(v))
		}
	}
	return func(in []*Tensor) ([]*Tensor, error) {
		if len(in) < 1 || len(in) > 2 || in[0] == nil {
			return nil, fmt.Errorf("%w: inputs", gonet.ErrModel)
		}
		x, sizes := in[0], fixed
		a, err := axisOf(int64(axis), len(x.shape))
		if err != nil {
			return nil, err
		}
		if t := optional(in, 1); t != nil {
			if sizes, err = list(t); err != nil {
				return nil, err
			}
		}
		if sizes == nil {
			// Since version 18, the last piece may be smaller.
			each := (x.shape[a] + count - 1) / count
			if opset < 18 && each*count != x.shape[a] {
				return nil, fmt.Errorf("%w: a size of %d in %d equal pieces", gonet.ErrShape, x.shape[a], count)
			}
			for left := x.shape[a]; len(sizes) < count; left -= min(each, left) {
				sizes = append(sizes, int64(min(each, left)))
			}
		}
		left := int64(x.shape[a])
		for _, size := range sizes {
			if size < 0 || size > left {
				return nil, fmt.Errorf("%w: pieces of %v for a size of %d", gonet.ErrShape, sizes, x.shape[a])
			}
			left -= size
		}
		if left != 0 || len(sizes) != count {
			return nil, fmt.Errorf("%w: %d pieces of %v for a size of %d", gonet.ErrShape, count, sizes, x.shape[a])
		}

		blocks, inner := product(x.shape[:a]), product(x.shape[a+1:])
		start := 0
		var pieces []*Tensor
		for _, size := range sizes {
			shape := slices.Clone(x.shape)
			shape[a] = int(size)
			from, n := start*inner, int(size)*inner
			start += int(size)
			if blocks == 1 && x.kind == floatKind {
				// The piece is in one part of the memory, so it can stay there.
				piece := x.withShape(shape)
				piece.floats = x.floats[from : from+n : from+n]
				pieces = append(pieces, piece)
				continue
			}
			piece, err := newTensor(x.kind, shape)
			if err != nil {
				return nil, err
			}
			for block := range blocks {
				piece.copyValues(block*n, x, block*x.shape[a]*inner+from, n)
			}
			pieces = append(pieces, piece)
		}
		return pieces, nil
	}, nil
}

// tile repeats a tensor in every dimension.
func tile(in []*Tensor) (*Tensor, error) {
	x := in[0]
	repeats, err := shapeFrom(in[1])
	if err != nil {
		return nil, err
	}
	if len(repeats) != len(x.shape) {
		return nil, fmt.Errorf("%w: %d repeats for %d dimensions", gonet.ErrShape, len(repeats), len(x.shape))
	}
	// Every dimension becomes two: the repeats, and the values that they repeat.
	shape := slices.Clone(x.shape)
	var p pairing
	for i, d := range x.shape {
		if d > 0 && repeats[i] > maxValues/d {
			return nil, fmt.Errorf("%w: %d repeats of shape %v are too large", gonet.ErrShape, repeats[i], x.shape)
		}
		shape[i] *= repeats[i]
		p.shape = append(p.shape, repeats[i], d)
		p.stepsA = append(p.stepsA, 0, product(x.shape[i+1:]))
		p.stepsB = append(p.stepsB, 0, 0)
	}
	out, err := newTensor(x.kind, shape)
	if err != nil || out.len() == 0 {
		return out, err
	}
	p = p.merged()
	size, step, _ := p.last()
	p.rows(0, p.count(), func(o, a, _ int) {
		if step == 1 {
			out.copyValues(o, x, a, size)
			return
		}
		for i := range size {
			out.copyValue(o+i, x, a+i*step)
		}
	})
	return out, nil
}

// cumulativeSum replaces each value by the sum of all values up to it, along one
// dimension.
func cumulativeSum(n *onnxfile.Node, opset int) (operator, error) {
	exclusive, reverse := n.Int("exclusive", 0) != 0, n.Int("reverse", 0) != 0
	return checked(2, 2, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		axis, err := list(in[1])
		if err != nil {
			return nil, err
		}
		if len(axis) != 1 {
			return nil, fmt.Errorf("%w: %d axes, want 1", gonet.ErrShape, len(axis))
		}
		a, err := axisOf(axis[0], len(x.shape))
		if err != nil {
			return nil, err
		}
		if x.kind == boolKind {
			return nil, want(x, floatKind)
		}
		out, err := newTensor(x.kind, x.shape)
		if err != nil {
			return nil, err
		}
		size, inner := x.shape[a], product(x.shape[a+1:])
		if x.kind == floatKind {
			sumUp(out.floats, x.floats, size, inner, exclusive, reverse)
		} else {
			sumUp(out.ints, x.ints, size, inner, exclusive, reverse)
		}
		return out, nil
	}), nil
}

func sumUp[T float32 | int64](out, x []T, size, inner int, exclusive, reverse bool) {
	for start := 0; start < len(x); start += size * inner {
		for j := range inner {
			at, step := start+j, inner
			if reverse {
				at, step = at+(size-1)*inner, -inner
			}
			var sum T
			for range size {
				if exclusive {
					out[at] = sum
				}
				sum += x[at]
				if !exclusive {
					out[at] = sum
				}
				at += step
			}
		}
	}
}
