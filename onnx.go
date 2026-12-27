package gonet

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// ExportONNX writes the network to w in the ONNX format, which other tools and
// languages can run. ImportONNX can read it again, but only Save keeps all
// numbers exactly.
//
// The model has an input named "input" and an output named "output", each with
// a row per sample. Scaling is part of the model, but an Encoder is not: such a
// model takes the values that Encoder.Encode returns.
//
// The model uses 32-bit numbers, so results differ slightly from Predict. The
// difference is larger for inputs that are large but vary little, such as Unix
// timestamps. ExportONNX returns ErrValue if a number does not fit in 32 bits.
func (nn *Network) ExportONNX(w io.Writer) error {
	model, err := nn.onnx()
	if err != nil {
		return fmt.Errorf("gonet: export ONNX: %w", err)
	}
	if _, err := w.Write(model); err != nil {
		return fmt.Errorf("gonet: export ONNX: %w", err)
	}
	return nil
}

// The numbers of fields and types come from onnx.proto in the ONNX project.
const (
	onnxIRVersion = 7
	onnxOpset     = 13 // the version of the operators
	onnxFloat     = 1  // TensorProto.FLOAT
	onnxInt       = 2  // AttributeProto.INT
)

func (nn *Network) onnx() (protobuf, error) {
	g := onnxGraph{last: "input"}
	outputs := len(nn.output().biases)

	if s := nn.scaling; !s.isZero() {
		g.add("Sub", "scaling_offset", s.Offsets)
		g.add("Div", "scaling_scale", s.Scales)
	}
	inputs := nn.inputs
	for i, l := range nn.layers {
		weights, biases := fmt.Sprintf("layer%d_weights", i), fmt.Sprintf("layer%d_biases", i)
		g.tensor(weights, l.weights, len(l.biases), inputs)
		g.tensor(biases, l.biases, len(l.biases))
		// The weights have a row per node, which Gemm calls transposed.
		g.node("Gemm", []string{weights, biases}, "transB", 1)
		switch l.activation {
		case Sigmoid:
			g.node("Sigmoid", nil, "", 0)
		case Tanh:
			g.node("Tanh", nil, "", 0)
		case ReLU:
			g.node("Relu", nil, "", 0)
		case Softmax:
			g.node("Softmax", nil, "axis", 1)
		case LeakyReLU: // the default slope is the same as gonet's
			g.node("LeakyRelu", nil, "", 0)
		case ELU:
			g.node("Elu", nil, "", 0)
		case GELU:
			// The Gelu operator is too new for some tools. This is
			// x * (1 + erf(x / sqrt(2))) / 2.
			x, name := g.last, fmt.Sprintf("layer%d_", i)
			g.add("Div", name+"sqrt2", []float64{math.Sqrt2})
			g.node("Erf", nil, "", 0)
			g.add("Add", name+"one", []float64{1})
			g.node("Mul", []string{x}, "", 0)
			g.add("Mul", name+"half", []float64{0.5})
		case SiLU:
			x := g.last
			g.node("Sigmoid", nil, "", 0)
			g.node("Mul", []string{x}, "", 0)
		}
		inputs = len(l.biases)
	}
	if s := nn.targetScaling; !s.isZero() {
		g.add("Mul", "target_scale", s.Scales)
		g.add("Add", "target_offset", s.Offsets)
	}
	g.node("Identity", nil, "", 0)
	if g.err != nil {
		return nil, g.err
	}

	var graph protobuf
	for i, node := range g.nodes {
		output := fmt.Sprintf("step%d", i)
		if i == len(g.nodes)-1 {
			output = "output"
		}
		node.text(2, output)
		graph.bytes(1, node)
	}
	graph.text(2, "gonet")
	for _, t := range g.tensors {
		graph.bytes(5, t)
	}
	graph.bytes(11, onnxValue("input", nn.inputs))
	graph.bytes(12, onnxValue("output", outputs))

	var opset, model protobuf
	opset.text(1, "") // the standard operators
	opset.integer(2, onnxOpset)
	model.integer(1, onnxIRVersion)
	model.text(2, "gonet")
	model.bytes(7, graph)
	model.bytes(8, opset)
	return model, nil
}

// onnxGraph collects the steps of a model. Each step takes the result of the
// one before as its first input.
type onnxGraph struct {
	nodes   []protobuf
	tensors []protobuf
	last    string // the result of the last step
	err     error
}

// node adds a step with further inputs, which are names of tensors, and an
// attribute unless its name is empty. An input can also be the result of an
// earlier step.
func (g *onnxGraph) node(operator string, inputs []string, attribute string, value uint64) {
	var n protobuf
	n.text(1, g.last)
	for _, input := range inputs {
		n.text(1, input)
	}
	g.last = fmt.Sprintf("step%d", len(g.nodes))
	n.text(3, g.last+"_"+operator)
	n.text(4, operator)
	if attribute != "" {
		var a protobuf
		a.text(1, attribute)
		a.integer(3, value)
		a.integer(20, onnxInt)
		n.bytes(5, a)
	}
	g.nodes = append(g.nodes, n)
}

// add adds a step that combines each column with its own value, or all with the
// same one.
func (g *onnxGraph) add(operator, name string, values []float64) {
	g.tensor(name, values, len(values))
	g.node(operator, []string{name}, "", 0)
}

func (g *onnxGraph) tensor(name string, values []float64, shape ...int) {
	var t protobuf
	for _, size := range shape {
		t.integer(1, uint64(size))
	}
	t.integer(2, onnxFloat)
	t.text(8, name)
	raw := make([]byte, 0, 4*len(values))
	for i, v := range values {
		f := float32(v)
		// A scale that becomes 0 would lead to a division by 0.
		if math.IsInf(float64(f), 0) || f == 0 && name == "scaling_scale" {
			g.err = fmt.Errorf("%w: %s: value %d is %v, which does not fit in 32 bits", ErrValue, name, i, v)
			return
		}
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(f))
	}
	t.bytes(9, raw)
	g.tensors = append(g.tensors, t)
}

// onnxValue describes an input or output of the model: any number of samples,
// each with size values.
func onnxValue(name string, size int) protobuf {
	var samples, values, shape, tensor, kind, value protobuf
	samples.text(2, "samples")
	values.integer(1, uint64(size))
	shape.bytes(1, samples)
	shape.bytes(1, values)
	tensor.integer(1, onnxFloat)
	tensor.bytes(2, shape)
	kind.bytes(1, tensor)
	value.text(1, name)
	value.bytes(2, kind)
	return value
}

// protobuf is a message in the Protocol Buffers format that ONNX files use.
type protobuf []byte

func (p *protobuf) integer(field int, v uint64) {
	*p = binary.AppendUvarint(*p, uint64(field)<<3)
	*p = binary.AppendUvarint(*p, v)
}

func (p *protobuf) bytes(field int, v []byte) {
	*p = binary.AppendUvarint(*p, uint64(field)<<3|2)
	*p = binary.AppendUvarint(*p, uint64(len(v)))
	*p = append(*p, v...)
}

func (p *protobuf) text(field int, v string) { p.bytes(field, []byte(v)) }
