package gonet

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
)

// ImportONNX reads a feedforward network from an ONNX model, such as one
// exported from PyTorch or scikit-learn. The result can be used, trained and
// saved like any other network.
//
// It supports fully connected layers with the activations of this package,
// batch normalization, constants that scale the inputs or outputs, and
// scikit-learn's StandardScaler and linear models. Batch normalization becomes
// part of the weights, so training continues without it. Dropout is ignored, and
// so are steps that turn a classifier's probabilities into labels; use Argmax.
// For a scikit-learn classifier with two classes, the only output is the
// probability of the second class. Anything else returns ErrUnsupported, with the
// name of the step. A file that is not a valid model returns ErrModel.
//
// Many PyTorch models end with a Linear layer because their loss contains the
// last activation. Use WithOutput to add it.
//
// ImportONNX reads r to the end, so limit the size of files that you do not
// trust.
func ImportONNX(r io.Reader) (*Network, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("gonet: import ONNX: %w", err)
	}
	g, err := parseONNX(data)
	if err != nil {
		return nil, fmt.Errorf("gonet: import ONNX: %w: %w", ErrModel, err)
	}
	nn, err := g.network()
	if err != nil {
		if !errors.Is(err, ErrUnsupported) {
			err = fmt.Errorf("%w: %w", ErrModel, err)
		}
		return nil, fmt.Errorf("gonet: import ONNX: %w", err)
	}
	return nn, nil
}

// WithOutput returns a copy of the network with another activation for the
// output layer, which must be Linear. This completes an imported classifier
// whose last activation was left out.
func (nn *Network) WithOutput(activation Activation) (*Network, error) {
	if current := nn.output().activation; current != Linear {
		return nil, fmt.Errorf("gonet: %w: the output activation is %q, not linear", ErrConfig, current)
	}
	if !activation.valid() {
		return nil, fmt.Errorf("gonet: %w: unknown activation %q", ErrConfig, activation)
	}
	if !nn.targetScaling.isZero() && activation != Linear {
		return nil, fmt.Errorf("gonet: %w: TargetScaling requires a linear output layer, not %q", ErrConfig, activation)
	}
	c := nn.Clone()
	c.output().activation = activation
	return c, nil
}

// onnxModel is the part of an ONNX model that an import needs.
type onnxModel struct {
	opset     int
	nodes     []*onnxNode
	constants map[string]*onnxTensor
	inputs    []onnxInput // without constants
	outputs   []string
	users     map[string][]*onnxNode // by the name of a value they take
}

type onnxInput struct {
	name string
	dims []int // -1 if the size may vary; nil if unknown
}

type onnxNode struct {
	name, operator, domain string
	inputs, outputs        []string
	attributes             map[string]*onnxAttribute
}

type onnxAttribute struct {
	f      float64
	i      int
	s      string
	tensor *onnxTensor
	floats []float64
}

// onnxTensor is read only when its values are needed, because a model can have
// tensors of other types that do not matter.
type onnxTensor struct {
	dims     []int
	kind     int
	raw      []byte
	hasRaw   bool
	floats   []float64
	ints     []float64
	external bool
}

// The other types of tensors, besides onnxFloat.
const (
	onnxInt32  = 6
	onnxInt64  = 7
	onnxDouble = 11
)

func parseONNX(data []byte) (*onnxModel, error) {
	m := &onnxModel{constants: map[string]*onnxTensor{}, users: map[string][]*onnxNode{}}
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
				m.opset = version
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

	produced := map[string]bool{"": true}
	for _, in := range m.inputs {
		produced[in.name] = true
	}
	for _, n := range m.nodes {
		for _, out := range n.outputs {
			if out == "" {
				continue // an optional output that is not used
			}
			if produced[out] || m.constants[out] != nil {
				return nil, fmt.Errorf("%q is defined twice", out)
			}
			produced[out] = true
		}
		for i, in := range n.inputs {
			if in != "" && !slices.Contains(n.inputs[:i], in) {
				m.users[in] = append(m.users[in], n)
			}
		}
	}
	m.foldConstants()
	return m, nil
}

func (m *onnxModel) readGraph(data []byte) error {
	var inputs []onnxInput
	err := readFields(data, func(f field) error {
		switch f.number {
		case 1:
			n, err := readNode(f.bytes)
			if err != nil {
				return err
			}
			m.nodes = append(m.nodes, n)
		case 5:
			name, t, err := readTensor(f.bytes)
			if err != nil {
				return err
			}
			m.constants[name] = t
		case 11, 12:
			in, err := readValue(f.bytes)
			if err != nil {
				return err
			}
			if f.number == 11 {
				inputs = append(inputs, in)
			} else {
				m.outputs = append(m.outputs, in.name)
			}
		}
		return nil
	})
	// Older models list their constants as inputs, too.
	for _, in := range inputs {
		if m.constants[in.name] == nil {
			m.inputs = append(m.inputs, in)
		}
	}
	return err
}

// foldConstants turns nodes that only name a constant into constants.
func (m *onnxModel) foldConstants() {
	var fold func(n *onnxNode)
	fold = func(n *onnxNode) {
		if !standardDomain(n.domain) || len(n.outputs) != 1 || m.constants[n.outputs[0]] != nil {
			return
		}
		var t *onnxTensor
		switch {
		case n.operator == "Constant" && n.attributes["value"] != nil:
			t = n.attributes["value"].tensor
		case n.operator == "Identity" && len(n.inputs) == 1:
			t = m.constants[n.inputs[0]]
		}
		if t != nil {
			m.constants[n.outputs[0]] = t
		}
	}
	// Nodes come after those they depend on, so one pass is enough.
	for _, n := range m.nodes {
		fold(n)
	}
}

func standardDomain(domain string) bool { return domain == "" || domain == "ai.onnx" }

func readNode(data []byte) (*onnxNode, error) {
	n := &onnxNode{attributes: map[string]*onnxAttribute{}}
	err := readFields(data, func(f field) error {
		switch f.number {
		case 1:
			n.inputs = append(n.inputs, string(f.bytes))
		case 2:
			n.outputs = append(n.outputs, string(f.bytes))
		case 3:
			n.name = string(f.bytes)
		case 4:
			n.operator = string(f.bytes)
		case 7:
			n.domain = string(f.bytes)
		case 5:
			var name string
			a := &onnxAttribute{}
			err := readFields(f.bytes, func(f field) (err error) {
				switch f.number {
				case 1:
					name = string(f.bytes)
				case 2:
					a.f = float64(math.Float32frombits(uint32(f.integer)))
				case 3:
					a.i = int(f.integer)
				case 4:
					a.s = string(f.bytes)
				case 5:
					_, a.tensor, err = readTensor(f.bytes)
				case 7:
					err = f.fixed(4, func(b []byte) {
						a.floats = append(a.floats, float64(math.Float32frombits(binary.LittleEndian.Uint32(b))))
					})
				}
				return err
			})
			n.attributes[name] = a
			return err
		}
		return nil
	})
	return n, err
}

func readTensor(data []byte) (name string, t *onnxTensor, err error) {
	t = &onnxTensor{}
	err = readFields(data, func(f field) error {
		var err error
		switch f.number {
		case 1:
			err = f.integers(func(v uint64) { t.dims = append(t.dims, int(v)) })
		case 2:
			t.kind = int(f.integer)
		case 4:
			err = f.fixed(4, func(b []byte) {
				t.floats = append(t.floats, float64(math.Float32frombits(binary.LittleEndian.Uint32(b))))
			})
		case 5, 7:
			err = f.integers(func(v uint64) { t.ints = append(t.ints, float64(int64(v))) })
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

func readValue(data []byte) (onnxInput, error) {
	var in onnxInput
	// The shape is in type, tensor_type, shape, and has a message for each
	// dimension.
	err := readFields(data, func(f field) error {
		switch f.number {
		case 1:
			in.name = string(f.bytes)
		case 2:
			return readPath(f.bytes, []int{1, 2}, func(shape []byte) error {
				in.dims = []int{}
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
					in.dims = append(in.dims, size)
					return err
				})
			})
		}
		return nil
	})
	return in, err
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

// values returns the tensor's numbers.
func (t *onnxTensor) values() ([]float64, error) {
	if t.external {
		return nil, fmt.Errorf("%w: values in a separate file", ErrUnsupported)
	}
	size := 1
	for _, d := range t.dims {
		if d <= 0 || size > maxParams/d {
			return nil, fmt.Errorf("invalid tensor shape %v", t.dims)
		}
		size *= d
	}
	var width int
	values := t.floats
	switch t.kind {
	case onnxFloat:
		width = 4
	case onnxDouble:
		width = 8
	case onnxInt32:
		width, values = 4, t.ints
	case onnxInt64:
		width, values = 8, t.ints
	default:
		return nil, fmt.Errorf("%w: tensor of type %d", ErrUnsupported, t.kind)
	}
	if t.hasRaw {
		if len(t.raw) != size*width {
			return nil, fmt.Errorf("tensor of shape %v has %d bytes", t.dims, len(t.raw))
		}
		values = make([]float64, size)
		for i := range values {
			b := t.raw[i*width:]
			switch t.kind {
			case onnxFloat:
				values[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b)))
			case onnxDouble:
				values[i] = math.Float64frombits(binary.LittleEndian.Uint64(b))
			case onnxInt32:
				values[i] = float64(int32(binary.LittleEndian.Uint32(b)))
			case onnxInt64:
				values[i] = float64(int64(binary.LittleEndian.Uint64(b)))
			}
		}
	}
	if len(values) != size {
		return nil, fmt.Errorf("tensor of shape %v has %d values", t.dims, len(values))
	}
	for _, v := range values {
		if !finite(v) {
			return nil, fmt.Errorf("tensor contains %v", v)
		}
	}
	return values, nil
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
