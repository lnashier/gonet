package onnx

import (
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/cpu"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// pairing says how the values of two tensors belong together. Where one has a
// size of 1 and the other does not, its values are repeated.
type pairing struct {
	shape          []int
	stepsA, stepsB []int // how far to go in each tensor per dimension
}

func pair(a, b []int) (pairing, error) {
	rank := max(len(a), len(b))
	p := pairing{shape: make([]int, rank), stepsA: make([]int, rank), stepsB: make([]int, rank)}
	sizeA, sizeB := 1, 1
	for i := rank - 1; i >= 0; i-- {
		da, db := 1, 1
		if j := i - rank + len(a); j >= 0 {
			da = a[j]
		}
		if j := i - rank + len(b); j >= 0 {
			db = b[j]
		}
		if da != db && da != 1 && db != 1 {
			return p, fmt.Errorf("%w: shapes %v and %v do not fit together", gonet.ErrShape, a, b)
		}
		p.shape[i] = da
		if da == 1 {
			p.shape[i] = db
		}
		if da != 1 {
			p.stepsA[i] = sizeA
		}
		if db != 1 {
			p.stepsB[i] = sizeB
		}
		sizeA, sizeB = sizeA*da, sizeB*db
	}
	return p, nil
}

// count returns how many rows the last dimension has.
func (p pairing) count() int {
	if slices.Contains(p.shape, 0) {
		return 0
	}
	return product(p.shape[:max(0, len(p.shape)-1)])
}

// rows calls f for some rows of the last dimension, with the positions of the
// first value of each in the result and in both tensors.
func (p pairing) rows(from, to int, f func(out, a, b int)) {
	outer := max(0, len(p.shape)-1)
	size, _, _ := p.last()
	at := make([]int, outer)
	a, b := 0, 0
	for i, rest := outer-1, from; i >= 0 && rest > 0; i-- {
		at[i] = rest % p.shape[i]
		rest /= p.shape[i]
		a, b = a+at[i]*p.stepsA[i], b+at[i]*p.stepsB[i]
	}
	for row := from; row < to; row++ {
		f(row*size, a, b)
		for i := outer - 1; i >= 0; i-- {
			at[i]++
			a, b = a+p.stepsA[i], b+p.stepsB[i]
			if at[i] < p.shape[i] {
				break
			}
			a, b = a-at[i]*p.stepsA[i], b-at[i]*p.stepsB[i]
			at[i] = 0
		}
	}
}

// each calls f for each value, with its positions.
func (p pairing) each(f func(out, a, b int)) {
	size, stepA, stepB := p.last()
	p.rows(0, p.count(), func(out, a, b int) {
		for i := range size {
			f(out+i, a+i*stepA, b+i*stepB)
		}
	})
}

// last returns the size and steps of the last dimension.
func (p pairing) last() (size, stepA, stepB int) {
	if len(p.shape) == 0 {
		return 1, 0, 0
	}
	i := len(p.shape) - 1
	return p.shape[i], p.stepsA[i], p.stepsB[i]
}

// merged returns the same pairs with as few dimensions as possible.
func (p pairing) merged() pairing {
	var m pairing
	for i := len(p.shape) - 1; i >= 0; i-- {
		size, stepA, stepB := p.shape[i], p.stepsA[i], p.stepsB[i]
		if size == 1 {
			continue
		}
		if len(m.shape) > 0 && stepA == m.shape[0]*m.stepsA[0] && stepB == m.shape[0]*m.stepsB[0] {
			m.shape[0] *= size
			continue
		}
		m.shape, m.stepsA, m.stepsB = slices.Insert(m.shape, 0, size), slices.Insert(m.stepsA, 0, stepA), slices.Insert(m.stepsB, 0, stepB)
	}
	return m
}

// share calls f for lists of n values that together cover all, from several
// cores if each has at least least values. The steps between the values in both
// tensors are those of last.
func (p pairing) share(least int, f func(out, a, b, n int)) {
	size, stepA, stepB := p.last()
	rows := p.count()
	if rows == 1 {
		cpu.Parallel(cpu.Cores(size, size, least), size, func(from, to int) { f(from, from*stepA, from*stepB, to-from) })
		return
	}
	cpu.Parallel(cpu.Cores(rows, rows*size, least), rows, func(from, to int) {
		p.rows(from, to, func(o, a, b int) { f(o, a, b, size) })
	})
}

// combine writes f of each pair of values to out. It calls f from several cores
// at once if there are many values.
func combine[T, R any](p pairing, out []R, a, b []T, f func(a, b T) R) {
	p = p.merged()
	_, stepA, stepB := p.last()
	p.share(minSimple, func(o, i, j, n int) {
		for k := range out[o : o+n] {
			out[o+k] = f(a[i+k*stepA], b[j+k*stepB])
		}
	})
}

// repeated keeps memory for combineLists.
var repeated = sync.Pool{New: func() any { return new([256]float32) }}

// combineLists is combine for a function that takes lists, such as addLists.
func combineLists(p pairing, out, a, b []float32, f func(dst, a, b []float32)) {
	p = p.merged()
	size, stepA, stepB := p.last()
	p.share(minSimple, func(o, i, j, n int) {
		if size == 1 || stepA == 1 && stepB == 1 {
			f(out[o:o+n], a[i:i+n], b[j:j+n])
			return
		}
		// One value goes with all of a list, so repeat it.
		same := repeated.Get().(*[256]float32)
		defer repeated.Put(same)
		value := a[i]
		if stepB == 0 {
			value = b[j]
		}
		for k := range same[:min(n, len(same))] {
			same[k] = value
		}
		for k := 0; k < n; k += len(same) {
			part := min(n-k, len(same))
			if stepB == 0 {
				f(out[o+k:][:part], a[i+k:][:part], same[:part])
			} else {
				f(out[o+k:][:part], same[:part], b[j+k:][:part])
			}
		}
	})
}

func expand(in []*Tensor) (*Tensor, error) {
	target, err := shapeFrom(in[1])
	if err != nil {
		return nil, err
	}
	p, err := pair(in[0].shape, target)
	if err != nil {
		return nil, err
	}
	return expandTo(in[0], p.shape)
}

// expandTo repeats the values of t to fill shape, which t must fit into.
func expandTo(t *Tensor, shape []int) (*Tensor, error) {
	if slices.Equal(t.shape, shape) {
		return t, nil
	}
	p, err := pair(t.shape, shape)
	if err != nil {
		return nil, err
	}
	out, err := newTensor(t.kind, p.shape)
	if err != nil {
		return nil, err
	}
	p.each(func(o, i, _ int) { out.copyValue(o, t, i) })
	return out, nil
}

// copyValue copies value j of from to value i of t, which has the same kind.
func (t *Tensor) copyValue(i int, from *Tensor, j int) {
	switch {
	case t.kind == floatKind:
		t.floats[i] = from.floats[j]
	case t.isBytes():
		t.bytes[i] = from.bytes[j]
	default:
		t.ints[i] = from.ints[j]
	}
}

// copyValues copies n values from position j of from to position i of t.
func (t *Tensor) copyValues(i int, from *Tensor, j, n int) {
	switch {
	case t.kind == floatKind:
		copy(t.floats[i:i+n], from.floats[j:j+n])
	case t.isBytes():
		copy(t.bytes[i:i+n], from.bytes[j:j+n])
	default:
		copy(t.ints[i:i+n], from.ints[j:j+n])
	}
}

// shapeFrom reads a shape from a tensor.
func shapeFrom(t *Tensor) ([]int, error) {
	values, err := list(t)
	if err != nil {
		return nil, err
	}
	shape := make([]int, len(values))
	for i, v := range values {
		if v < 0 || v > int64(maxValues) {
			return nil, fmt.Errorf("%w: shape %v", gonet.ErrShape, values)
		}
		shape[i] = int(v)
	}
	return shape, nil
}

func shape(n *onnxfile.Node, opset int) (operator, error) {
	start, end := n.Int("start", 0), n.Int("end", math.MaxInt)
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		rank := len(in[0].shape)
		limit := func(i int) int {
			if i < 0 {
				i += rank
			}
			return min(max(i, 0), rank)
		}
		var sizes []int64
		for i := limit(start); i < limit(end); i++ {
			sizes = append(sizes, int64(in[0].shape[i]))
		}
		return &Tensor{shape: []int{len(sizes)}, kind: intKind, ints: sizes}, nil
	}), nil
}

func constantOfShape(n *onnxfile.Node, opset int) (operator, error) {
	value := &Tensor{floats: []float32{0}}
	if a := n.Attributes["value"]; a != nil && a.Tensor != nil {
		var err error
		if value, err = fromFile(a.Tensor); err != nil {
			return nil, err
		}
		if value.len() != 1 {
			return nil, fmt.Errorf("%d values, want 1", value.len())
		}
	}
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		shape, err := shapeFrom(in[0])
		if err != nil {
			return nil, err
		}
		out, err := newTensor(value.kind, shape)
		if err != nil {
			return nil, err
		}
		for i := range out.len() {
			out.copyValue(i, value, 0)
		}
		return out, nil
	}), nil
}

func reshape(n *onnxfile.Node, opset int) (operator, error) {
	allowZero := n.Int("allowzero", 0) != 0
	return checked(2, 2, func(in []*Tensor) (*Tensor, error) {
		x := in[0]
		target, err := list(in[1])
		if err != nil {
			return nil, err
		}
		wrong := fmt.Errorf("%w: shape %v cannot become %v", gonet.ErrShape, x.shape, target)
		shape, unknown := make([]int, len(target)), -1
		for i, v := range target {
			switch {
			case v == -1 && unknown < 0:
				unknown, shape[i] = i, 1
			case v == 0 && !allowZero:
				if i >= len(x.shape) {
					return nil, wrong
				}
				shape[i] = x.shape[i]
			case v < 0 || v > int64(maxValues):
				return nil, wrong
			default:
				shape[i] = int(v)
			}
		}
		size, err := sizeOf(shape)
		if err != nil {
			return nil, err
		}
		if unknown >= 0 {
			if size == 0 || x.len()%size != 0 {
				return nil, wrong
			}
			shape[unknown] = x.len() / size
			size = x.len()
		}
		if size != x.len() {
			return nil, wrong
		}
		return x.withShape(shape), nil
	}), nil
}

// axesFor returns a function that reads the axes of a step. They are an
// attribute, or since version 13 the second input.
func axesFor(n *onnxfile.Node) func(in []*Tensor) ([]int64, error) {
	if a := n.Attributes["axes"]; a != nil {
		axes := make([]int64, len(a.Ints))
		for i, v := range a.Ints {
			axes[i] = int64(v)
		}
		return func([]*Tensor) ([]int64, error) { return axes, nil }
	}
	return func(in []*Tensor) ([]int64, error) {
		if t := optional(in, 1); t != nil {
			return list(t)
		}
		return nil, nil
	}
}

func unsqueeze(n *onnxfile.Node, opset int) (operator, error) {
	axesOf := axesFor(n)
	return checked(1, 2, func(in []*Tensor) (*Tensor, error) {
		axes, err := axesOf(in)
		if err != nil {
			return nil, err
		}
		x := in[0]
		added := make([]bool, len(x.shape)+len(axes))
		for _, v := range axes {
			a, err := axisOf(v, len(added))
			if err != nil {
				return nil, err
			}
			if added[a] {
				return nil, fmt.Errorf("%w: axis %d occurs twice", gonet.ErrShape, v)
			}
			added[a] = true
		}
		shape, rest := make([]int, len(added)), x.shape
		for i := range shape {
			if shape[i] = 1; !added[i] {
				shape[i], rest = rest[0], rest[1:]
			}
		}
		return x.withShape(shape), nil
	}), nil
}

func squeeze(n *onnxfile.Node, opset int) (operator, error) {
	axesOf := axesFor(n)
	return checked(1, 2, func(in []*Tensor) (*Tensor, error) {
		axes, err := axesOf(in)
		if err != nil {
			return nil, err
		}
		x := in[0]
		removed := make([]bool, len(x.shape))
		for i, d := range x.shape {
			removed[i] = len(axes) == 0 && d == 1
		}
		for _, v := range axes {
			a, err := axisOf(v, len(x.shape))
			if err != nil {
				return nil, err
			}
			if x.shape[a] != 1 {
				return nil, fmt.Errorf("%w: axis %d has size %d, want 1", gonet.ErrShape, v, x.shape[a])
			}
			removed[a] = true
		}
		var shape []int
		for i, d := range x.shape {
			if !removed[i] {
				shape = append(shape, d)
			}
		}
		return x.withShape(shape), nil
	}), nil
}

func transpose(n *onnxfile.Node, opset int) (operator, error) {
	var order []int
	if a := n.Attributes["perm"]; a != nil {
		order = a.Ints
		sorted := slices.Sorted(slices.Values(order))
		for i, v := range sorted {
			if i != v {
				return nil, fmt.Errorf("order %v", order)
			}
		}
	}
	return checked(1, 1, func(in []*Tensor) (*Tensor, error) {
		rank, order := len(in[0].shape), order
		if order == nil {
			for i := range rank {
				order = append(order, rank-1-i)
			}
		}
		if len(order) != rank {
			return nil, fmt.Errorf("%w: order %v for %d dimensions", gonet.ErrShape, order, rank)
		}
		return permute(in[0], order), nil
	}), nil
}

// permute changes the order of the dimensions: dimension i of the result is
// dimension order[i] of t.
func permute(t *Tensor, order []int) *Tensor {
	p := pairing{shape: make([]int, len(order)), stepsA: make([]int, len(order)), stepsB: make([]int, len(order))}
	for i, from := range order {
		p.shape[i] = t.shape[from]
		p.stepsA[i] = product(t.shape[from+1:])
	}
	shape := p.shape
	p = p.merged()
	_, step, _ := p.last()
	if t.kind == floatKind {
		out := newFloats(shape)
		p.share(minSimple, func(o, a, _, n int) {
			if step == 1 {
				copy(out.floats[o:o+n], t.floats[a:])
				return
			}
			for i := range out.floats[o : o+n] {
				out.floats[o+i] = t.floats[a+i*step]
			}
		})
		return out
	}
	out := &Tensor{shape: shape, kind: t.kind, ints: make([]int64, len(t.ints))}
	p.each(func(o, a, _ int) { out.ints[o] = t.ints[a] })
	return out
}

func concat(n *onnxfile.Node, opset int) (operator, error) {
	if n.Attributes["axis"] == nil {
		return nil, errAttribute
	}
	axis := int64(n.Int("axis", 0))
	return checked(1, math.MaxInt, func(in []*Tensor) (*Tensor, error) {
		first := in[0]
		a, err := axisOf(axis, len(first.shape))
		if err != nil {
			return nil, err
		}
		shape := slices.Clone(first.shape)
		shape[a] = 0
		for _, t := range in {
			if t == nil || t.kind != first.kind || len(t.shape) != len(shape) ||
				!slices.Equal(t.shape[:a], shape[:a]) || !slices.Equal(t.shape[a+1:], shape[a+1:]) {
				return nil, fmt.Errorf("%w: tensors that do not fit together", gonet.ErrShape)
			}
			shape[a] += t.shape[a]
		}
		out, err := newTensor(first.kind, shape)
		if err != nil {
			return nil, err
		}
		at := 0
		for block := range product(shape[:a]) {
			for _, t := range in {
				size := product(t.shape[a:])
				out.copyValues(at, t, block*size, size)
				at += size
			}
		}
		return out, nil
	}), nil
}

func gather(n *onnxfile.Node, opset int) (operator, error) {
	axis := int64(n.Int("axis", 0))
	return checked(2, 2, func(in []*Tensor) (*Tensor, error) {
		x, indexes := in[0], in[1]
		if err := want(indexes, intKind); err != nil {
			return nil, err
		}
		a, err := axisOf(axis, len(x.shape))
		if err != nil {
			return nil, err
		}
		out, err := newTensor(x.kind, slices.Concat(x.shape[:a], indexes.shape, x.shape[a+1:]))
		if err != nil {
			return nil, err
		}
		count, size := int64(x.shape[a]), product(x.shape[a+1:])
		at := 0
		for block := range product(x.shape[:a]) {
			for _, i := range indexes.ints {
				if i < -count || i >= count {
					return nil, fmt.Errorf("%w: index %d for %d values", gonet.ErrValue, i, count)
				}
				if i < 0 {
					i += count
				}
				out.copyValues(at, x, (block*int(count)+int(i))*size, size)
				at += size
			}
		}
		return out, nil
	}), nil
}

func slice(n *onnxfile.Node, opset int) (operator, error) {
	// Before version 10, the settings were attributes.
	var fixed [4][]int64
	for i, name := range []string{"starts", "ends", "axes"} {
		if a := n.Attributes[name]; a != nil {
			for _, v := range a.Ints {
				fixed[i] = append(fixed[i], int64(v))
			}
		}
	}
	return checked(1, 5, func(in []*Tensor) (*Tensor, error) {
		x, settings := in[0], fixed
		for i := range settings {
			if t := optional(in, i+1); t != nil {
				var err error
				if settings[i], err = list(t); err != nil {
					return nil, err
				}
			}
		}
		starts, ends, axes, steps := settings[0], settings[1], settings[2], settings[3]
		if len(ends) != len(starts) || axes != nil && len(axes) != len(starts) || steps != nil && len(steps) != len(starts) {
			return nil, fmt.Errorf("%w: lists of different lengths", gonet.ErrShape)
		}

		p := pairing{shape: slices.Clone(x.shape), stepsA: make([]int, len(x.shape)), stepsB: make([]int, len(x.shape))}
		for i := range x.shape {
			p.stepsA[i] = product(x.shape[i+1:])
		}
		offset := 0
		done := make([]bool, len(x.shape))
		for i := range starts {
			axis, step := int64(i), int64(1)
			if axes != nil {
				axis = axes[i]
			}
			if steps != nil {
				step = steps[i]
			}
			a, err := axisOf(axis, len(x.shape))
			if err != nil {
				return nil, err
			}
			if step == 0 || step == math.MinInt64 || done[a] {
				return nil, fmt.Errorf("%w: step %d on axis %d", gonet.ErrShape, step, axis)
			}
			done[a] = true
			start, count := span(starts[i], ends[i], step, int64(x.shape[a]))
			p.shape[a] = int(count)
			offset += int(start) * p.stepsA[a]
			if count > 1 {
				p.stepsA[a] *= int(step)
			}
		}
		out, err := newTensor(x.kind, p.shape)
		if err != nil {
			return nil, err
		}
		p.each(func(o, a, _ int) { out.copyValue(o, x, offset+a) })
		return out, nil
	}), nil
}

// span returns the first position and the number of values of a slice from start
// to end, of a dimension with size values. Both can count from the end.
func span(start, end, step, size int64) (first, count int64) {
	low, high := int64(0), size // the range of positions for a positive step
	if step < 0 {
		low, high = -1, size-1
	}
	limit := func(i int64) int64 {
		if i < 0 {
			i += size
		}
		return min(max(i, low), high)
	}
	start, end = limit(start), limit(end)
	if step > 0 && start < end {
		return start, (end-start-1)/step + 1
	}
	if step < 0 && start > end {
		return start, (start-end-1)/-step + 1
	}
	return 0, 0
}
