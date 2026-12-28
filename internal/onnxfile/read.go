// Package onnxfile reads and writes ONNX files. It knows their format, but not
// what the operators in them do.
package onnxfile

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
)

// ErrUnsupported means that a file is valid, but contains something that this
// package does not read.
var ErrUnsupported = errors.New("unsupported model")

// Model is the content of an ONNX file.
type Model struct {
	Opset     int // version of the standard operators
	Nodes     []*Node
	Constants map[string]*Tensor
	Inputs    []Value // without constants
	Outputs   []Value
}

// Value describes an input or output of a model.
type Value struct {
	Name string
	Kind Kind
	Dims []int // -1 if the size may vary; nil if the shape is not known
}

// Node is one step of a model.
type Node struct {
	Name, Operator, Domain string
	Inputs, Outputs        []string // empty names are left out
	Attributes             map[string]*Attribute
}

// Attribute is a setting of a node. Only the field for its type is set.
type Attribute struct {
	Float  float64
	Int    int
	Text   string
	Tensor *Tensor
	Floats []float64
	Ints   []int
}

// Kind is the type of the numbers in a tensor.
type Kind int

const (
	Float32 Kind = 1
	Uint8   Kind = 2
	Int8    Kind = 3
	Int32   Kind = 6
	Int64   Kind = 7
	Text    Kind = 8
	Bool    Kind = 9
	Float16 Kind = 10
	Float64 Kind = 11
)

// size returns the bytes that one number takes in a file, or 0 if this package
// does not read the kind.
func (k Kind) size() int {
	switch k {
	case Bool, Uint8, Int8:
		return 1
	case Float32, Int32:
		return 4
	case Float64, Int64:
		return 8
	}
	return 0
}

// Tensor holds the numbers of a constant. They are converted only on request,
// because a model can have tensors of other kinds that do not matter.
type Tensor struct {
	Dims []int
	Kind Kind

	raw      []byte
	hasRaw   bool
	floats   []float64
	ints     []int64
	external bool
}

// FromFloat32s returns a constant with the given numbers.
func FromFloat32s(values []float32, dims ...int) *Tensor {
	t := &Tensor{Dims: slices.Clone(dims), Kind: Float32, hasRaw: true, raw: make([]byte, 0, 4*len(values))}
	for _, v := range values {
		t.raw = binary.LittleEndian.AppendUint32(t.raw, math.Float32bits(v))
	}
	return t
}

// Standard reports whether the operator is one of ONNX itself, and not an
// extension.
func (n *Node) Standard() bool { return standardDomain(n.Domain) }

func standardDomain(domain string) bool { return domain == "" || domain == "ai.onnx" }

func (n *Node) String() string {
	return fmt.Sprintf("operator %s (node %q)", n.Operator, n.Name)
}

// Int returns an attribute, or missing if the node does not have it.
func (n *Node) Int(attribute string, missing int) int {
	if a := n.Attributes[attribute]; a != nil {
		return a.Int
	}
	return missing
}

// Float returns an attribute, or missing if the node does not have it.
func (n *Node) Float(attribute string, missing float64) float64 {
	if a := n.Attributes[attribute]; a != nil {
		return a.Float
	}
	return missing
}

// Parse reads a model. The model keeps parts of data.
func Parse(data []byte) (*Model, error) {
	m := &Model{Constants: map[string]*Tensor{}}
	var graph []byte
	err := readFields(data, func(f field) error {
		switch f.number {
		case 7:
			graph = f.bytes
		case 8:
			var domain string
			var version int
			err := readFields(f.bytes, func(f field) error {
				switch f.number {
				case 1:
					domain = string(f.bytes)
				case 2:
					version = int(f.integer)
				}
				return nil
			})
			if standardDomain(domain) {
				m.Opset = version
			}
			return err
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if graph == nil {
		return nil, errors.New("no graph")
	}
	if err := m.readGraph(graph); err != nil {
		return nil, err
	}
	if err := m.checkNames(); err != nil {
		return nil, err
	}
	m.foldConstants()
	return m, nil
}

// checkNames makes sure that every value is defined once.
func (m *Model) checkNames() error {
	produced := map[string]bool{}
	for _, in := range m.Inputs {
		produced[in.Name] = true
	}
	for _, n := range m.Nodes {
		for _, out := range n.Outputs {
			if out == "" {
				continue // an optional output that is not used
			}
			if produced[out] || m.Constants[out] != nil {
				return fmt.Errorf("%q is defined twice", out)
			}
			produced[out] = true
		}
	}
	return nil
}

func (m *Model) readGraph(data []byte) error {
	var inputs []Value
	err := readFields(data, func(f field) error {
		switch f.number {
		case 1:
			n, err := readNode(f.bytes)
			if err != nil {
				return err
			}
			m.Nodes = append(m.Nodes, n)
		case 5:
			name, t, err := readTensor(f.bytes)
			if err != nil {
				return err
			}
			m.Constants[name] = t
		case 11, 12:
			v, err := readValue(f.bytes)
			if err != nil {
				return err
			}
			if f.number == 11 {
				inputs = append(inputs, v)
			} else {
				m.Outputs = append(m.Outputs, v)
			}
		}
		return nil
	})
	// Older models list their constants as inputs, too.
	for _, in := range inputs {
		if m.Constants[in.Name] == nil {
			m.Inputs = append(m.Inputs, in)
		}
	}
	return err
}

// foldConstants turns nodes that only name a constant into constants. It
// removes these nodes.
func (m *Model) foldConstants() {
	var rest []*Node
	for _, n := range m.Nodes { // each comes after those it depends on
		var t *Tensor
		if n.Standard() && len(n.Outputs) == 1 {
			switch {
			case n.Operator == "Constant":
				t = n.constant()
			case n.Operator == "Identity" && len(n.Inputs) == 1:
				t = m.Constants[n.Inputs[0]]
			}
		}
		if t == nil {
			rest = append(rest, n)
			continue
		}
		m.Constants[n.Outputs[0]] = t
	}
	m.Nodes = rest
}

// constant returns the value of a Constant node, or nil if it is of a kind that
// this package does not read.
func (n *Node) constant() *Tensor {
	for name, a := range n.Attributes {
		switch name {
		case "value":
			return a.Tensor
		case "value_float":
			return &Tensor{Kind: Float32, floats: []float64{a.Float}}
		case "value_int":
			return &Tensor{Kind: Int64, ints: []int64{int64(a.Int)}}
		case "value_floats":
			return &Tensor{Kind: Float32, Dims: []int{len(a.Floats)}, floats: a.Floats}
		case "value_ints":
			t := &Tensor{Kind: Int64, Dims: []int{len(a.Ints)}}
			for _, v := range a.Ints {
				t.ints = append(t.ints, int64(v))
			}
			return t
		}
	}
	return nil
}

func readNode(data []byte) (*Node, error) {
	n := &Node{Attributes: map[string]*Attribute{}}
	err := readFields(data, func(f field) error {
		switch f.number {
		case 1:
			n.Inputs = append(n.Inputs, string(f.bytes))
		case 2:
			n.Outputs = append(n.Outputs, string(f.bytes))
		case 3:
			n.Name = string(f.bytes)
		case 4:
			n.Operator = string(f.bytes)
		case 7:
			n.Domain = string(f.bytes)
		case 5:
			var name string
			a := &Attribute{}
			err := readFields(f.bytes, func(f field) (err error) {
				switch f.number {
				case 1:
					name = string(f.bytes)
				case 2:
					a.Float = float64(math.Float32frombits(uint32(f.integer)))
				case 3:
					a.Int = int(f.integer)
				case 4:
					a.Text = string(f.bytes)
				case 5:
					_, a.Tensor, err = readTensor(f.bytes)
				case 7:
					err = f.fixed(4, func(b []byte) {
						a.Floats = append(a.Floats, float64(math.Float32frombits(binary.LittleEndian.Uint32(b))))
					})
				case 8:
					err = f.integers(func(v uint64) { a.Ints = append(a.Ints, int(v)) })
				}
				return err
			})
			n.Attributes[name] = a
			return err
		}
		return nil
	})
	return n, err
}

// ParseTensor reads a file that holds a single tensor.
func ParseTensor(data []byte) (*Tensor, error) {
	_, t, err := readTensor(data)
	return t, err
}

func readTensor(data []byte) (name string, t *Tensor, err error) {
	t = &Tensor{}
	err = readFields(data, func(f field) error {
		var err error
		switch f.number {
		case 1:
			err = f.integers(func(v uint64) { t.Dims = append(t.Dims, int(v)) })
		case 2:
			t.Kind = Kind(f.integer)
		case 4:
			err = f.fixed(4, func(b []byte) {
				t.floats = append(t.floats, float64(math.Float32frombits(binary.LittleEndian.Uint32(b))))
			})
		case 5, 7:
			err = f.integers(func(v uint64) { t.ints = append(t.ints, int64(v)) })
		case 8:
			name = string(f.bytes)
		case 9:
			t.raw, t.hasRaw = f.bytes, true
		case 10:
			err = f.fixed(8, func(b []byte) {
				t.floats = append(t.floats, math.Float64frombits(binary.LittleEndian.Uint64(b)))
			})
		case 14:
			t.external = f.integer != 0
		}
		return err
	})
	return name, t, err
}

func readValue(data []byte) (Value, error) {
	var v Value
	// The shape is in type, tensor_type, shape, and has a message for each
	// dimension.
	err := readFields(data, func(f field) error {
		switch f.number {
		case 1:
			v.Name = string(f.bytes)
		case 2:
			err := readPath(f.bytes, []int{1}, func(tensor []byte) error {
				return readFields(tensor, func(f field) error {
					if f.number == 1 {
						v.Kind = Kind(f.integer)
					}
					return nil
				})
			})
			if err != nil {
				return err
			}
			return readPath(f.bytes, []int{1, 2}, func(shape []byte) error {
				v.Dims = []int{}
				return readFields(shape, func(f field) error {
					if f.number != 1 {
						return nil
					}
					size := -1
					err := readFields(f.bytes, func(f field) error {
						if f.number == 1 {
							size = int(f.integer)
						}
						return nil
					})
					v.Dims = append(v.Dims, size)
					return err
				})
			})
		}
		return nil
	})
	return v, err
}

// readPath calls read with the message that is found by following the fields
// in path.
func readPath(data []byte, path []int, read func([]byte) error) error {
	if len(path) == 0 {
		return read(data)
	}
	return readFields(data, func(f field) error {
		if f.number != path[0] {
			return nil
		}
		return readPath(f.bytes, path[1:], read)
	})
}

// Size returns the number of values, and checks that the tensor has as many as
// its shape says.
func (t *Tensor) Size() (int, error) {
	if t.external {
		return 0, fmt.Errorf("%w: values in a separate file", ErrUnsupported)
	}
	width := t.Kind.size()
	if width == 0 {
		return 0, fmt.Errorf("%w: tensor of type %d", ErrUnsupported, t.Kind)
	}
	have := len(t.floats) + len(t.ints)
	if t.hasRaw {
		if len(t.raw)%width != 0 {
			return 0, fmt.Errorf("tensor of shape %v has %d bytes", t.Dims, len(t.raw))
		}
		have = len(t.raw) / width
	}
	if have == 0 {
		if !slices.Contains(t.Dims, 0) || slices.Min(t.Dims) < 0 {
			return 0, fmt.Errorf("tensor of shape %v has no values", t.Dims)
		}
		return 0, nil
	}
	size := 1
	for _, d := range t.Dims {
		// This also keeps the size from overflowing.
		if d <= 0 || size > have/d {
			return 0, fmt.Errorf("tensor of shape %v has %d values", t.Dims, have)
		}
		size *= d
	}
	if size != have {
		return 0, fmt.Errorf("tensor of shape %v has %d values", t.Dims, have)
	}
	return size, nil
}

// IsFloat reports whether the values are floating-point numbers.
func (t *Tensor) IsFloat() bool { return t.Kind == Float32 || t.Kind == Float64 }

// convert calls a function for each value: float if IsFloat, and integer otherwise.
func (t *Tensor) convert(float func(i int, v float64), integer func(i int, v int64)) error {
	size, err := t.Size()
	if err != nil {
		return err
	}
	for i := range size {
		if !t.hasRaw {
			if t.IsFloat() && i < len(t.floats) {
				float(i, t.floats[i])
			} else if !t.IsFloat() && i < len(t.ints) {
				integer(i, t.ints[i])
			} else {
				return fmt.Errorf("the values do not have type %d", t.Kind)
			}
			continue
		}
		switch t.Kind {
		case Float32:
			float(i, float64(math.Float32frombits(binary.LittleEndian.Uint32(t.raw[4*i:]))))
		case Float64:
			float(i, math.Float64frombits(binary.LittleEndian.Uint64(t.raw[8*i:])))
		case Int32:
			integer(i, int64(int32(binary.LittleEndian.Uint32(t.raw[4*i:]))))
		case Int64:
			integer(i, int64(binary.LittleEndian.Uint64(t.raw[8*i:])))
		case Int8:
			integer(i, int64(int8(t.raw[i])))
		default:
			integer(i, int64(t.raw[i]))
		}
	}
	return nil
}

// Float64s returns the values as 64-bit floating-point numbers.
func (t *Tensor) Float64s() ([]float64, error) {
	size, err := t.Size()
	if err != nil {
		return nil, err
	}
	values := make([]float64, size)
	err = t.convert(func(i int, v float64) { values[i] = v }, func(i int, v int64) { values[i] = float64(v) })
	return values, err
}

// Float32s returns the values as 32-bit floating-point numbers.
func (t *Tensor) Float32s() ([]float32, error) {
	size, err := t.Size()
	if err != nil {
		return nil, err
	}
	values := make([]float32, size)
	if t.Kind == Float32 && t.hasRaw { // weights, which can be large
		for i := range values {
			values[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.raw[4*i:]))
		}
		return values, nil
	}
	err = t.convert(func(i int, v float64) { values[i] = float32(v) }, func(i int, v int64) { values[i] = float32(v) })
	return values, err
}

// Bytes returns the values of a tensor of type Uint8 or Int8, 8 bits each.
func (t *Tensor) Bytes() ([]uint8, error) {
	size, err := t.Size()
	if err != nil {
		return nil, err
	}
	if t.Kind != Uint8 && t.Kind != Int8 {
		return nil, errors.New("the values are not 8-bit integers")
	}
	values := make([]uint8, size)
	err = t.convert(nil, func(i int, v int64) { values[i] = uint8(v) })
	return values, err
}

// Int64s returns the values as integers. The tensor must not hold
// floating-point numbers.
func (t *Tensor) Int64s() ([]int64, error) {
	size, err := t.Size()
	if err != nil {
		return nil, err
	}
	if t.IsFloat() {
		return nil, errors.New("the values are not integers")
	}
	values := make([]int64, size)
	err = t.convert(nil, func(i int, v int64) { values[i] = v })
	return values, err
}

// field is a field of a message in the Protocol Buffers format.
type field struct {
	number  int
	integer uint64 // also holds the bits of a fixed-size number
	bytes   []byte // for a string, a message or a list of numbers
	size    int    // of a fixed-size number, in bytes
}

// readFields calls read for each field of a message.
func readFields(data []byte, read func(field) error) error {
	for len(data) > 0 {
		key, n := binary.Uvarint(data)
		if n <= 0 || key>>3 == 0 || key>>3 > math.MaxInt32 {
			return errors.New("not a valid ONNX file")
		}
		data = data[n:]
		f := field{number: int(key >> 3)}
		switch key & 7 {
		case 0:
			if f.integer, n = binary.Uvarint(data); n <= 0 {
				return errors.New("invalid number")
			}
		case 1, 5:
			if n = 4; key&7 == 1 {
				n = 8
			}
			if len(data) < n {
				return errors.New("file is cut off")
			}
			f.size, f.bytes = n, data[:n]
			for i, b := range f.bytes {
				f.integer |= uint64(b) << (8 * i)
			}
		case 2:
			size, m := binary.Uvarint(data)
			if m <= 0 || size > uint64(len(data)-m) {
				return errors.New("file is cut off")
			}
			n = m + int(size)
			f.bytes = data[m:n:n]
		default:
			return errors.New("not a valid ONNX file")
		}
		data = data[n:]
		if err := read(f); err != nil {
			return err
		}
	}
	return nil
}

// integers calls add for each integer in the field, which holds one or, if
// packed, a list of them.
func (f field) integers(add func(uint64)) error {
	if f.bytes == nil {
		add(f.integer)
		return nil
	}
	for b := f.bytes; len(b) > 0; {
		v, n := binary.Uvarint(b)
		if n <= 0 {
			return errors.New("invalid number")
		}
		add(v)
		b = b[n:]
	}
	return nil
}

// fixed calls add for each number of the given size in the field.
func (f field) fixed(size int, add func([]byte)) error {
	if len(f.bytes)%size != 0 {
		return errors.New("invalid list of numbers")
	}
	for b := f.bytes; len(b) > 0; b = b[size:] {
		add(b[:size])
	}
	return nil
}
