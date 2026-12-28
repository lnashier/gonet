package onnx

import (
	"math/bits"
	"sync"
)

// buffer is memory for the values of tensors during a run. Several tensors can
// have the same buffer, such as one before and after a change of its shape. Run
// counts them, and reuses the memory when none is left. Tensors that a caller
// can see have no buffer, so nothing overwrites them.
type buffer struct {
	values []float32
	uses   int  // how many values of the model have it
	free   bool // the step that runs now may overwrite it; see reuse
}

// smallBuffer is the size, in values, below which reusing memory is not worth
// it.
const smallBuffer = 1 << 8

// unused has buffers of 1<<i values at position i.
var unused [64]sync.Pool

// newFloats returns a tensor with any values. The size of the shape must be
// valid.
func newFloats(shape []int) *Tensor {
	t := &Tensor{shape: shape}
	size := product(shape)
	if size < smallBuffer {
		t.floats = make([]float32, size)
		return t
	}
	class := bits.Len(uint(size - 1))
	b, ok := unused[class].Get().(*buffer)
	if !ok {
		b = &buffer{values: make([]float32, 1<<class)}
	}
	t.buffer, t.floats = b, b.values[:size:size]
	return t
}

// reuse returns a tensor for a result with the shape of x, which holds
// floating-point numbers. It has the memory of x if nothing else needs that, so
// a step may write a value only after it has read those of x that it depends on.
func reuse(x *Tensor) *Tensor {
	if x.buffer != nil && x.buffer.free {
		return x.withShape(x.shape)
	}
	return newFloats(x.shape)
}

// add notes that a value of the model has the buffer.
func (b *buffer) add() {
	if b != nil {
		b.uses++
	}
}

// remove is the opposite of add.
func (b *buffer) remove() {
	if b == nil {
		return
	}
	if b.uses--; b.uses == 0 {
		unused[bits.Len(uint(len(b.values)-1))].Put(b)
	}
}
