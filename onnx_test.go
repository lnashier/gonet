package gonet

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/rand/v2"
	"testing"
)

// message holds the fields of a protobuf message by number. Integers are
// uint64 and everything else is []byte.
type message map[int][]any

func parseMessage(t *testing.T, data []byte) message {
	t.Helper()
	m := message{}
	uvarint := func() uint64 {
		v, n := binary.Uvarint(data)
		if n <= 0 {
			t.Fatal("invalid protobuf")
		}
		data = data[n:]
		return v
	}
	for len(data) > 0 {
		key := uvarint()
		field := int(key >> 3)
		switch key & 7 {
		case 0:
			m[field] = append(m[field], uvarint())
		case 2:
			n := uvarint()
			if n > uint64(len(data)) {
				t.Fatal("invalid protobuf length")
			}
			m[field] = append(m[field], data[:n])
			data = data[n:]
		default:
			t.Fatalf("unexpected protobuf type %d", key&7)
		}
	}
	return m
}

func (m message) text(field int) string { return string(m[field][0].([]byte)) }

// runONNX computes the output of an exported model for one input, following
// the definitions of the operators.
func runONNX(t *testing.T, model []byte, input []float64) []float64 {
	graph := parseMessage(t, parseMessage(t, model)[7][0].([]byte))
	values := map[string][]float32{}
	for _, raw := range graph[5] {
		tensor := parseMessage(t, raw.([]byte))
		size, data := 1, tensor[9][0].([]byte)
		for _, d := range tensor[1] {
			size *= int(d.(uint64))
		}
		if len(data) != 4*size {
			t.Fatalf("%s: %d bytes for %d values", tensor.text(8), len(data), size)
		}
		for ; len(data) > 0; data = data[4:] {
			values[tensor.text(8)] = append(values[tensor.text(8)], math.Float32frombits(binary.LittleEndian.Uint32(data)))
		}
	}
	for _, x := range input {
		values["input"] = append(values["input"], float32(x))
	}
	for _, raw := range graph[1] {
		node := parseMessage(t, raw.([]byte))
		var in [][]float32
		for _, name := range node[1] {
			v, ok := values[string(name.([]byte))]
			if !ok {
				t.Fatalf("%s is used before it is computed", name)
			}
			in = append(in, v)
		}
		each := func(f func(i int, x float32) float32) []float32 {
			out := make([]float32, len(in[0]))
			for i, x := range in[0] {
				out[i] = f(i, x)
			}
			return out
		}
		activation := func(a Activation) []float32 {
			v := make([]float64, len(in[0]))
			for i, x := range in[0] {
				v[i] = float64(x)
			}
			a.apply(v)
			return each(func(i int, _ float32) float32 { return float32(v[i]) })
		}
		var out []float32
		switch operator := node.text(4); operator {
		case "Sub":
			out = each(func(i int, x float32) float32 { return x - in[1][i%len(in[1])] })
		case "Div":
			out = each(func(i int, x float32) float32 { return x / in[1][i%len(in[1])] })
		case "Mul":
			out = each(func(i int, x float32) float32 { return x * in[1][i%len(in[1])] })
		case "Add":
			out = each(func(i int, x float32) float32 { return x + in[1][i%len(in[1])] })
		case "Identity":
			out = in[0]
		case "Gemm":
			for i, sum := range in[2] {
				for j, x := range in[0] {
					sum += in[1][i*len(in[0])+j] * x
				}
				out = append(out, sum)
			}
		case "LeakyRelu":
			out = activation(LeakyReLU)
		case "Elu":
			out = activation(ELU)
		case "Erf":
			out = each(func(_ int, x float32) float32 { return float32(math.Erf(float64(x))) })
		case "Relu":
			out = activation(ReLU)
		case "Sigmoid":
			out = activation(Sigmoid)
		case "Tanh":
			out = activation(Tanh)
		case "Softmax":
			out = activation(Softmax)
		default:
			t.Fatalf("unknown operator %q", operator)
		}
		values[node.text(2)] = out
	}
	var output []float64
	for _, y := range values["output"] {
		output = append(output, float64(y))
	}
	return output
}

func TestExportONNX(t *testing.T) {
	scaling := Scaling{Offsets: []float64{5, -100}, Scales: []float64{2, 50}}
	targetScaling := Scaling{Offsets: []float64{1000, 0, 3}, Scales: []float64{10, 1, 0.5}}
	for _, output := range activations {
		for _, scaled := range []bool{false, true} {
			cfg := Config{Inputs: 2, Layers: []Layer{{4, ReLU}, {5, Tanh}, {3, output}}, Seed: 1}
			if scaled {
				cfg.Scaling = scaling
				if output == Linear {
					cfg.TargetScaling = targetScaling
				}
			}
			nn := mustNew(t, cfg)
			for _, l := range nn.layers {
				for i := range l.biases {
					l.biases[i] = rand.Float64()
				}
			}
			var buf bytes.Buffer
			if err := nn.ExportONNX(&buf); err != nil {
				t.Fatal(err)
			}
			for range 10 {
				input := []float64{10 * rand.Float64(), -200 * rand.Float64()}
				got, want := runONNX(t, buf.Bytes(), input), mustPredict(t, nn, input...)
				if len(got) != len(want) {
					t.Fatalf("%s: got %d outputs, want %d", output, len(got), len(want))
				}
				for i := range want {
					if math.Abs(got[i]-want[i]) > 1e-4*max(1, math.Abs(want[i])) {
						t.Errorf("%s, scaled %t: output %d is %v, want %v", output, scaled, i, got[i], want[i])
					}
				}
			}
		}
	}
}

type brokenWriter struct{}

func (brokenWriter) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }

func TestExportONNXErrors(t *testing.T) {
	nn := mustNew(t, Config{Inputs: 1, Layers: []Layer{{1, Linear}}})
	if err := nn.ExportONNX(brokenWriter{}); !errors.Is(err, io.ErrClosedPipe) {
		t.Errorf("err = %v, want ErrClosedPipe", err)
	}
	nn.layers[0].weights[0] = 1e300
	if err := nn.ExportONNX(io.Discard); !errors.Is(err, ErrValue) {
		t.Errorf("large weight: %v, want ErrValue", err)
	}
	nn = mustNew(t, Config{Inputs: 1, Layers: []Layer{{1, Linear}},
		Scaling: Scaling{Offsets: []float64{0}, Scales: []float64{1e-300}}})
	if err := nn.ExportONNX(io.Discard); !errors.Is(err, ErrValue) {
		t.Errorf("tiny scale: %v, want ErrValue", err)
	}
}
