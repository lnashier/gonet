package onnx

import (
	"fmt"
	"slices"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// maxValues limits the size of one tensor, so that a damaged model cannot use up
// all memory.
var maxValues = 1 << 28

// Tensor holds numbers in any number of dimensions, one row after another. Make
// one with Floats or Ints. A Tensor that Run returned may share its data with
// others, so do not change it.
type Tensor struct {
	shape  []int
	kind   kind
	floats []float32
	ints   []int64 // also for bools, as 0 and 1
	bytes  []uint8 // for 8-bit integers

	buffer   *buffer // of floats, or nil if their memory must not be reused
	prepared *strips // instead of floats, for a weight matrix; see prepare
}

type kind int

const (
	floatKind kind = iota
	intKind
	boolKind
	byteKind   // from 0 to 255
	signedKind // from -128 to 127
)

func (k kind) String() string { return []string{"float", "int", "bool", "uint8", "int8"}[k] }

// Floats returns a tensor of 32-bit floating-point numbers. It keeps data and
// does not copy it. Without a shape, it has one dimension.
func Floats(data []float32, shape ...int) Tensor {
	if len(shape) == 0 {
		shape = []int{len(data)}
	}
	return Tensor{shape: slices.Clone(shape), floats: data}
}

// Ints returns a tensor of integers. It keeps data and does not copy it. Without
// a shape, it has one dimension.
func Ints(data []int64, shape ...int) Tensor {
	if len(shape) == 0 {
		shape = []int{len(data)}
	}
	return Tensor{shape: slices.Clone(shape), kind: intKind, ints: data}
}

// Shape returns the size of each dimension.
func (t Tensor) Shape() []int { return slices.Clone(t.shape) }

// Floats returns the numbers, or nil if the tensor does not hold floating-point
// numbers.
func (t Tensor) Floats() []float32 { return t.floats }

// Ints returns the numbers, or nil if the tensor holds floating-point numbers. A
// tensor of yes/no values has 1 for yes and 0 for no.
func (t Tensor) Ints() []int64 { return t.ints }

// check returns an error if the shape does not fit the data.
func (t Tensor) check() error {
	have := t.len()
	size, err := sizeOf(t.shape)
	if err != nil {
		return err
	}
	if size != have {
		return fmt.Errorf("%w: shape %v with %d values", gonet.ErrShape, t.shape, have)
	}
	return nil
}

// checkNaN returns an error if the tensor contains NaN.
func (t Tensor) checkNaN() error {
	for i, v := range t.floats {
		if v != v {
			return fmt.Errorf("%w: value %d is NaN", gonet.ErrValue, i)
		}
	}
	return nil
}

// len returns the number of values.
func (t *Tensor) len() int { return len(t.floats) + len(t.ints) + len(t.bytes) }

// sizeOf returns the number of values in a tensor of the given shape.
func sizeOf(shape []int) (int, error) {
	size := 1
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("%w: shape %v", gonet.ErrShape, shape)
		}
		if d > 0 && size > maxValues/d {
			return 0, fmt.Errorf("%w: shape %v is too large", gonet.ErrShape, shape)
		}
		size *= d
	}
	return size, nil
}

// product is sizeOf for a shape that is known to be valid.
func product(shape []int) int {
	size := 1
	for _, d := range shape {
		size *= d
	}
	return size
}

// newTensor returns a tensor of zeros.
func newTensor(k kind, shape []int) (*Tensor, error) {
	size, err := sizeOf(shape)
	if err != nil {
		return nil, err
	}
	if k == floatKind {
		t := newFloats(slices.Clone(shape))
		clear(t.floats)
		return t, nil
	}
	t := &Tensor{shape: slices.Clone(shape), kind: k}
	if t.isBytes() {
		t.bytes = make([]uint8, size)
	} else {
		t.ints = make([]int64, size)
	}
	return t, nil
}

// withShape returns a tensor with the same data in another shape, which must
// have the same size.
func (t *Tensor) withShape(shape []int) *Tensor {
	c := *t
	c.shape = slices.Clone(shape)
	return &c
}

// kindOf returns how a tensor holds the numbers of a kind in a file. For 8-bit
// integers, see byteKindOf.
func kindOf(k onnxfile.Kind) (kind, error) {
	switch k {
	case onnxfile.Float32, onnxfile.Float64:
		return floatKind, nil
	case onnxfile.Int64, onnxfile.Int32, onnxfile.Int8, onnxfile.Uint8:
		return intKind, nil
	case onnxfile.Bool:
		return boolKind, nil
	}
	return 0, fmt.Errorf("%w: values of type %d", gonet.ErrUnsupported, k)
}

// byteKindOf returns the kind for 8-bit integers in a file, and ok if they are.
func byteKindOf(k onnxfile.Kind) (_ kind, ok bool) {
	switch k {
	case onnxfile.Uint8:
		return byteKind, true
	case onnxfile.Int8:
		return signedKind, true
	}
	return 0, false
}

// fromFile converts a constant of a model.
func fromFile(c *onnxfile.Tensor) (*Tensor, error) {
	if k, ok := byteKindOf(c.Kind); ok {
		bytes, err := c.Bytes()
		if err != nil {
			return nil, err
		}
		return &Tensor{shape: slices.Clone(c.Dims), kind: k, bytes: bytes}, nil
	}
	k, err := kindOf(c.Kind)
	if err != nil {
		return nil, err
	}
	t := &Tensor{shape: slices.Clone(c.Dims), kind: k}
	if k == floatKind {
		t.floats, err = c.Float32s()
	} else {
		t.ints, err = c.Int64s()
	}
	if err != nil {
		return nil, err
	}
	return t, nil
}

// axisOf turns an axis that may count from the end into one from 0 to rank-1.
func axisOf(axis int64, rank int) (int, error) {
	if axis < -int64(rank) || axis >= int64(rank) {
		return 0, fmt.Errorf("%w: axis %d for %d dimensions", gonet.ErrShape, axis, rank)
	}
	if axis < 0 {
		axis += int64(rank)
	}
	return int(axis), nil
}
