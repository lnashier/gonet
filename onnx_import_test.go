package gonet

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"os"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/lnashier/gonet/internal/onnxfile"
)

const (
	onnxInt32  = int(onnxfile.Int32)
	onnxInt64  = int(onnxfile.Int64)
	onnxDouble = int(onnxfile.Float64)
)

// onnxFile builds ONNX models for tests.
type onnxFile struct {
	graph  onnxfile.Message
	opset  uint64
	inputs []uint64 // the input's shape; 0 is a size that may vary
}

func newONNXFile(shape ...uint64) *onnxFile { return &onnxFile{opset: 17, inputs: shape} }

func (f *onnxFile) constant(name string, kind int, values []float64, dims ...int) *onnxFile {
	var t onnxfile.Message
	for _, d := range dims {
		t.Integer(1, uint64(d))
	}
	t.Integer(2, uint64(kind))
	t.Text(8, name)
	var raw []byte
	for _, v := range values {
		switch kind {
		case onnxFloat:
			raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(float32(v)))
		case onnxDouble:
			raw = binary.LittleEndian.AppendUint64(raw, math.Float64bits(v))
		case onnxInt64:
			raw = binary.LittleEndian.AppendUint64(raw, uint64(int64(v)))
		case onnxInt32:
			raw = binary.LittleEndian.AppendUint32(raw, uint32(int32(v)))
		default: // a type of one byte, such as bool
			raw = append(raw, byte(v))
		}
	}
	t.Bytes(9, raw)
	f.graph.Bytes(5, t)
	return f
}

// packed returns numbers in the form that files use for lists.
func packed(values []float32) (b []byte) {
	for _, v := range values {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
	}
	return b
}

// node adds a step. In inputs and outputs, names are separated by spaces, and _
// is one that is left out. An attribute is an int or a float32.
func (f *onnxFile) node(operator, inputs, outputs string, attributes ...any) *onnxFile {
	var n onnxfile.Message
	if domain, name, ok := strings.Cut(operator, ":"); ok {
		n.Text(7, domain)
		operator = name
	}
	for i, names := range []string{inputs, outputs} {
		for _, name := range strings.Fields(names) {
			n.Text(i+1, strings.TrimPrefix(name, "_"))
		}
	}
	n.Text(3, "the_"+operator)
	n.Text(4, operator)
	for i := 0; i < len(attributes); i += 2 {
		var a onnxfile.Message
		a.Text(1, attributes[i].(string))
		switch v := attributes[i+1].(type) {
		case int:
			a.Integer(3, uint64(v))
		case string:
			a.Text(4, v)
		case []float32:
			a.Bytes(7, packed(v))
		case float32:
			a.Fixed(2, math.Float32bits(v))
		}
		n.Bytes(5, a)
	}
	f.graph.Bytes(1, n)
	return f
}

func (f *onnxFile) model(outputs ...string) []byte {
	var shape, tensor, kind, input, opset, model onnxfile.Message
	for _, size := range f.inputs {
		var d onnxfile.Message
		if size > 0 {
			d.Integer(1, size)
		} else {
			d.Text(2, "n")
		}
		shape.Bytes(1, d)
	}
	tensor.Integer(1, onnxFloat)
	tensor.Bytes(2, shape)
	kind.Bytes(1, tensor)
	input.Text(1, "x")
	if f.inputs != nil {
		input.Bytes(2, kind)
	}
	graph := append(onnxfile.Message(nil), f.graph...)
	graph.Bytes(11, input)
	for _, name := range outputs {
		var out onnxfile.Message
		out.Text(1, name)
		graph.Bytes(12, out)
	}
	opset.Integer(2, f.opset)
	model.Bytes(8, opset)
	model.Bytes(7, graph)
	return model
}

// layers adds two inputs, two hidden nodes and one output, as 2x2 and 2x1
// weights that MatMul takes, with biases.
func (f *onnxFile) layers() *onnxFile {
	return f.
		constant("w1", onnxFloat, []float64{1, 2, 3, -4}, 2, 2).
		constant("b1", onnxFloat, []float64{0.5, -1}, 2).
		constant("w2", onnxFloat, []float64{2, -3}, 2, 1).
		constant("b2", onnxFloat, []float64{4}, 1)
}

func TestImportONNX(t *testing.T) {
	relu := func(x float64) float64 { return max(x, 0) }
	// What the layers compute.
	plain := func(x, y float64) float64 { return 2*relu(x+3*y+0.5) - 3*relu(2*x-4*y-1) + 4 }
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

	gelu := func(x float64) float64 { return x * (1 + math.Erf(x/math.Sqrt2)) / 2 }

	for _, tt := range []struct {
		name string
		file []byte
		want func(x, y float64) []float64
	}{
		{"matmul and add", newONNXFile(0, 2).layers().
			node("MatMul", "x w1", "a").node("Add", "a b1", "b").node("Relu", "b", "c").
			node("MatMul", "c w2", "d").node("Add", "b2 d", "y").model("y"),
			func(x, y float64) []float64 { return []float64{plain(x, y)} }},
		{"gemm", newONNXFile(0, 2).layers().
			constant("w1t", onnxFloat, []float64{1, 3, 2, -4}, 2, 2).
			node("Gemm", "x w1t b1", "b", "transB", 1).node("Relu", "b", "c").node("Gemm", "c w2 b2", "y").model("y"),
			func(x, y float64) []float64 { return []float64{plain(x, y)} }},
		{"gemm with factors", newONNXFile(0, 2).layers().
			node("Gemm", "x w1 b1", "y", "alpha", float32(2), "beta", float32(0.5)).model("y"),
			func(x, y float64) []float64 { return []float64{2*(x+3*y) + 0.25, 2*(2*x-4*y) - 0.5} }},
		{"no biases", newONNXFile().layers().node("MatMul", "x w1", "a").node("Tanh", "a", "y").model("y"),
			func(x, y float64) []float64 { return []float64{math.Tanh(x + 3*y), math.Tanh(2*x - 4*y)} }},
		{"single sample", newONNXFile(2).layers().node("MatMul", "x w1", "a").node("Softmax", "a", "y", "axis", 0).model("y"),
			func(x, y float64) []float64 {
				p := sigmoid(x + 3*y - (2*x - 4*y))
				return []float64{p, 1 - p}
			}},
		{"steps without effect", newONNXFile(0, 1, 2).layers().
			constant("shape", onnxInt64, []float64{-1, 2}, 2).constant("ratio", onnxFloat, []float64{0.5}).constant("off", 9, []float64{0}).
			node("Flatten", "x", "x1").node("Cast", "x1", "x2", "to", onnxFloat).node("Gemm", "x2 w1 b1", "b").
			node("Dropout", "b ratio off", "b3 mask").node("Relu", "b3", "c").node("Reshape", "c shape", "c1").
			node("Identity", "b2", "b2again").node("Gemm", "c1 w2 b2again", "d").node("Identity", "d", "y").model("y"),
			func(x, y float64) []float64 { return []float64{plain(x, y)} }},
		{"input scaling", newONNXFile(0, 2).layers().
			constant("mean", onnxFloat, []float64{3, -1}, 1, 2).constant("std", onnxDouble, []float64{2, 4}, 2).constant("half", onnxFloat, []float64{0.5}).
			node("Sub", "x mean", "x1").node("Div", "x1 std", "x2").node("Mul", "half x2", "x3").node("Add", "x3 half", "x4").
			node("Gemm", "x4 w1 b1", "y").model("y"),
			func(x, y float64) []float64 {
				x, y = (x-3)/2*0.5+0.5, (y+1)/4*0.5+0.5
				return []float64{x + 3*y + 0.5, 2*x - 4*y - 1}
			}},
		{"scaler", newONNXFile(0, 2).layers().
			node("ai.onnx.ml:Scaler", "x", "x1", "offset", []float32{3, -1}, "scale", []float32{0.5}).node("Gemm", "x1 w1 b1", "y").model("y"),
			func(x, y float64) []float64 {
				x, y = (x-3)*0.5, (y+1)*0.5
				return []float64{x + 3*y + 0.5, 2*x - 4*y - 1}
			}},
		{"other activations", newONNXFile(0, 2).layers().
			node("Gemm", "x w1 b1", "a").node("LeakyRelu", "a", "b").node("Gemm", "b w1", "c").node("Elu", "c", "d", "alpha", float32(1)).
			node("Gemm", "d w1", "e").node("Gelu", "e", "f", "approximate", "none").node("Gemm", "f w2", "g").node("Swish", "g", "y").model("y"),
			func(x, y float64) []float64 {
				leaky := func(x float64) float64 { return max(x, 0.01*x) }
				elu := func(x float64) float64 { return max(x, 0) + math.Exp(min(x, 0)) - 1 }
				a, b := leaky(x+3*y+0.5), leaky(2*x-4*y-1)
				c, d := elu(a+3*b), elu(2*a-4*b)
				e, g := gelu(c+3*d), gelu(2*c-4*d)
				z := 2*e - 3*g
				return []float64{z * sigmoid(z)}
			}},
		{"activations in several steps", newONNXFile(0, 2).layers().
			constant("r", onnxDouble, []float64{math.Sqrt2}).constant("q", onnxDouble, []float64{math.Sqrt2 / 2}).
			constant("one", onnxFloat, []float64{1}).constant("half", onnxFloat, []float64{0.5}).constant("two", onnxFloat, []float64{2}).
			node("Gemm", "x w1 b1", "a").
			node("Div", "a r", "a1").node("Erf", "a1", "a2").node("Add", "a2 one", "a3").node("Mul", "a a3", "a4").node("Mul", "a4 half", "b").
			node("Gemm", "b w1", "c").
			node("Mul", "q c", "c1").node("Erf", "c1", "c2").node("Add", "one c2", "c3").node("Div", "c3 two", "c4").node("Mul", "c4 c", "d").
			node("Gemm", "d w2", "e").node("Sigmoid", "e", "e1").node("Mul", "e e1", "y").model("y"),
			func(x, y float64) []float64 {
				a, b := gelu(x+3*y+0.5), gelu(2*x-4*y-1)
				c, d := gelu(a+3*b), gelu(2*a-4*b)
				z := 2*c - 3*d
				return []float64{z * sigmoid(z)}
			}},
		{"batch normalization", newONNXFile(0, 2).layers().
			constant("s", onnxFloat, []float64{2, -3}, 2).constant("o", onnxFloat, []float64{0.5, 1}, 2).
			constant("m", onnxFloat, []float64{1, -1}, 2).constant("v", onnxDouble, []float64{3.75, 0}, 2).
			node("BatchNormalization", "x s o m v", "x1", "epsilon", float32(0.25)).node("MatMul", "x1 w1", "a").
			node("BatchNormalization", "a s o m v", "b", "epsilon", float32(0.25)).node("Relu", "b", "y").model("y"),
			func(x, y float64) []float64 {
				x, y = (x-1)/2*2+0.5, (y+1)/0.5*-3+1
				a, b := x+3*y, 2*x-4*y
				return []float64{relu((a-1)/2*2 + 0.5), relu((b+1)/0.5*-3 + 1)}
			}},
		{"logistic regression", newONNXFile(0, 2).
			node("ai.onnx.ml:LinearClassifier", "x", "l p", "coefficients", []float32{-1, -2, 1, 2}, "intercepts", []float32{-0.5, 0.5}, "post_transform", "LOGISTIC").
			node("ai.onnx.ml:Normalizer", "p", "p1", "norm", "L1").node("Cast", "l", "label", "to", onnxInt64).node("ai.onnx.ml:ZipMap", "p1", "map").model("label", "map"),
			func(x, y float64) []float64 { return []float64{sigmoid(x + 2*y + 0.5)} }},
		{"linear classifier with softmax", newONNXFile(0, 2).layers().
			node("Sub", "x b1", "x1").
			node("ai.onnx.ml:LinearClassifier", "x1", "l p", "coefficients", []float32{1, 2, 3, 4}, "intercepts", []float32{0, 1}, "post_transform", "SOFTMAX").
			node("ai.onnx.ml:Normalizer", "p", "p1", "norm", "L1").model("l", "p1"),
			func(x, y float64) []float64 {
				x, y = x-0.5, y+1
				p := sigmoid(x + 2*y - (3*x + 4*y + 1))
				return []float64{p, 1 - p}
			}},
		{"linear regression", newONNXFile(0, 2).
			node("ai.onnx.ml:LinearRegressor", "x", "y", "coefficients", []float32{1, 2}, "intercepts", []float32{3}).model("y"),
			func(x, y float64) []float64 { return []float64{x + 2*y + 3} }},
		{"negative input scaling", newONNXFile(0, 2).layers().
			constant("one", onnxFloat, []float64{1}, 1).constant("c", onnxFloat, []float64{2, -3}, 2).
			node("Sub", "one x", "x1").node("Mul", "x1 c", "x2").node("Gemm", "x2 w1 b1", "y").model("y"),
			func(x, y float64) []float64 {
				x, y = (1-x)*2, (1-y)*-3
				return []float64{x + 3*y + 0.5, 2*x - 4*y - 1}
			}},
		{"calculations between layers", newONNXFile(0, 2).layers().
			constant("c", onnxFloat, []float64{2, -3}, 2).constant("d", onnxFloat, []float64{5}).
			node("Gemm", "x w1 b1", "a").node("Mul", "a c", "a1").node("Sub", "d a1", "a2").node("Relu", "a2", "b").
			node("Div", "b c", "b1x").node("Add", "b1x d", "b2x").node("Gemm", "b2x w2 b2", "y").model("y"),
			func(x, y float64) []float64 {
				a, b := relu(5-2*(x+3*y+0.5)), relu(5+3*(2*x-4*y-1))
				return []float64{2*(a/2+5) - 3*(b/-3+5) + 4}
			}},
		{"output scaling", newONNXFile(0, 2).layers().
			constant("c", onnxFloat, []float64{2, 3}, 2).
			node("Gemm", "x w1 b1", "a").node("Mul", "a c", "b").node("Add", "b c", "y").model("y"),
			func(x, y float64) []float64 { return []float64{2*(x+3*y+0.5) + 2, 3*(2*x-4*y-1) + 3} }},
		{"negative output scaling", newONNXFile(0, 2).layers().
			constant("c", onnxFloat, []float64{-2, 3}, 2).
			node("Gemm", "x w1 b1", "a").node("Mul", "a c", "y").model("y"),
			func(x, y float64) []float64 { return []float64{-2 * (x + 3*y + 0.5), 3 * (2*x - 4*y - 1)} }},
		{"classifier with two classes", newONNXFile(0, 2).layers().
			constant("one", onnxFloat, []float64{1}).constant("names", 8, nil, 2).constant("shape", onnxInt64, []float64{-1}, 1).
			node("MatMul", "x w1", "a").node("Add", "a b1", "b").node("Relu", "b", "c").node("MatMul", "c w2", "d").node("Add", "d b2", "e").
			node("Sigmoid", "e", "p").node("Sub", "one p", "q").node("Concat", "q p", "both", "axis", 1).
			node("ArgMax", "both", "best").node("ai.onnx.ml:ArrayFeatureExtractor", "names best", "l").node("Reshape", "l shape", "label").
			node("ai.onnx.ml:ZipMap", "both", "map").model("label", "map"),
			func(x, y float64) []float64 { return []float64{sigmoid(plain(x, y))} }},
		{"classifier with labels", newONNXFile(0, 2).layers().
			node("Gemm", "x w1 b1", "a").node("Softmax", "a", "p", "axis", -1).
			node("Identity", "p", "all").node("ArgMax", "p", "label").model("label", "p", "all"),
			func(x, y float64) []float64 {
				p := sigmoid(x + 3*y + 0.5 - (2*x - 4*y - 1))
				return []float64{p, 1 - p}
			}},
	} {
		nn, err := ImportONNX(bytes.NewReader(tt.file))
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		for _, input := range [][]float64{{0, 0}, {1, 0.5}, {-2, 0.25}, {0.75, -1.5}} {
			if got, want := mustPredict(t, nn, input...), tt.want(input[0], input[1]); !near(got, want) {
				t.Errorf("%s: Predict(%v) = %v, want %v", tt.name, input, got, want)
			}
		}
	}
}

// TestImportONNXFiles reads small models that PyTorch 2.16 and scikit-learn 1.10
// have written, and compares the results with those of onnxruntime. From the
// first file, the metadata was removed.
func TestImportONNXFiles(t *testing.T) {
	content, err := os.ReadFile("testdata/onnx/expected.json")
	if err != nil {
		t.Fatal(err)
	}
	var files map[string]struct{ Inputs, Outputs [][]float64 }
	if err := json.Unmarshal(content, &files); err != nil {
		t.Fatal(err)
	}
	if len(files) != 8 {
		t.Errorf("got %d files, want 8", len(files))
	}
	for name, want := range files {
		model, err := os.ReadFile("testdata/onnx/" + name)
		if err != nil {
			t.Fatal(err)
		}
		nn, err := ImportONNX(bytes.NewReader(model))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		outputs, err := nn.PredictBatch(want.Inputs)
		if err != nil {
			t.Fatal(err)
		}
		for i, output := range outputs {
			if len(output) != len(want.Outputs[i]) {
				t.Fatalf("%s: got %d outputs, want %d", name, len(output), len(want.Outputs[i]))
			}
			for j := range output {
				if math.Abs(output[j]-want.Outputs[i][j]) > 1e-6 {
					t.Errorf("%s: sample %d: got %v, want %v", name, i, output, want.Outputs[i])
				}
			}
		}
	}
}

// Files can hold the same numbers in different ways.
func TestImportONNXFormats(t *testing.T) {
	doubles := func(values ...float64) (b []byte) {
		for _, v := range values {
			b = binary.LittleEndian.AppendUint64(b, math.Float64bits(v))
		}
		return b
	}
	tensor := func(name string, kind, field int, values []byte, dims ...byte) onnxfile.Message {
		var t onnxfile.Message
		t.Bytes(1, dims) // a packed list
		t.Integer(2, uint64(kind))
		t.Text(8, name)
		t.Bytes(field, values)
		return t
	}
	f := newONNXFile(0, 2)
	f.graph.Bytes(5, tensor("w", onnxFloat, 4, packed([]float32{1, 2, 3, 4}), 2, 2))
	f.graph.Bytes(5, tensor("b", onnxDouble, 10, doubles(5, 6), 2))
	f.graph.Bytes(5, tensor("shape", onnxInt64, 7, append(bytes.Repeat([]byte{0xff}, 9), 1, 2), 2)) // -1 and 2
	f.constant("c", onnxInt32, []float64{-1, 2}, 2)
	// Older files list constants as inputs, too.
	var listed onnxfile.Message
	listed.Text(1, "w")
	f.graph.Bytes(11, listed)
	// A constant can also be a step.
	var value, step onnxfile.Message
	value.Text(1, "value")
	value.Bytes(5, tensor("", onnxFloat, 4, packed([]float32{10}), 1))
	step.Text(2, "ten")
	step.Text(4, "Constant")
	step.Bytes(5, value)
	f.graph.Bytes(1, step)

	nn, err := ImportONNX(bytes.NewReader(f.node("Reshape", "x shape", "a").node("Gemm", "a w b", "d").
		node("Mul", "d c", "e").node("Add", "e ten", "y").model("y")))
	if err != nil {
		t.Fatal(err)
	}
	// 1+3+5 = 9 and 2+4+6 = 12, times -1 and 2, plus 10.
	if got := mustPredict(t, nn, 1, 1); !near(got, []float64{1, 34}) {
		t.Errorf("Predict = %v, want 1 and 34", got)
	}

	var external onnxfile.Message
	external.Integer(1, 2)
	external.Integer(1, 1)
	external.Integer(2, onnxFloat)
	external.Text(8, "w")
	external.Integer(14, 1)
	f = newONNXFile(0, 2)
	f.graph.Bytes(5, external)
	if _, err := ImportONNX(bytes.NewReader(f.node("Gemm", "x w", "y").model("y"))); !errors.Is(err, ErrUnsupported) {
		t.Errorf("weights in another file: %v, want ErrUnsupported", err)
	}
}

// An exported network must come back with the same structure and, up to
// rounding, the same predictions.
func TestExportThenImportONNX(t *testing.T) {
	scaling := Scaling{Offsets: []float64{5, -100}, Scales: []float64{2, 50}}
	targetScaling := Scaling{Offsets: []float64{1000, 0, 3}, Scales: []float64{10, 1, 0.5}}
	for _, output := range activations {
		cfg := Config{Inputs: 2, Scaling: scaling, Layers: []Layer{{4, ReLU}, {5, Linear}, {6, Tanh}, {3, output}}, Seed: 1}
		if output == Linear {
			cfg.TargetScaling = targetScaling
		}
		nn := mustNew(t, cfg)
		var buf bytes.Buffer
		if err := nn.ExportONNX(&buf); err != nil {
			t.Fatal(err)
		}
		got, err := ImportONNX(&buf)
		if err != nil {
			t.Fatal(err)
		}
		if !near(got.scaling.Offsets, nn.scaling.Offsets) || !near(got.scaling.Scales, nn.scaling.Scales) ||
			!near(got.targetScaling.Offsets, nn.targetScaling.Offsets) || !near(got.targetScaling.Scales, nn.targetScaling.Scales) {
			t.Errorf("%s: the scaling changed", output)
		}
		if len(got.layers) != len(nn.layers) {
			t.Fatalf("%s: got %d layers, want %d", output, len(got.layers), len(nn.layers))
		}
		for i := range nn.layers {
			if got.layers[i].activation != nn.layers[i].activation {
				t.Errorf("%s: layer %d is %q, want %q", output, i, got.layers[i].activation, nn.layers[i].activation)
			}
		}
		a, b := mustPredict(t, got, 3, -70), mustPredict(t, nn, 3, -70)
		for i := range b {
			if math.Abs(a[i]-b[i]) > 1e-6*max(1, math.Abs(b[i])) {
				t.Errorf("%s: output %d is %v, want %v", output, i, a[i], b[i])
			}
		}
	}
}

func TestImportONNXRejects(t *testing.T) {
	base := func() *onnxFile { return newONNXFile(0, 2).layers() }
	for _, tt := range []struct {
		name string
		file []byte
		want error
		text string // in the message
	}{
		{"unknown operator", base().node("Conv", "x w1", "y").model("y"), ErrUnsupported, `operator Conv (node "the_Conv")`},
		{"other domain", base().node("com.example:Relu", "x", "y").model("y"), ErrUnsupported, "com.example"},
		{"skip connection", base().node("Gemm", "x w1 b1", "a").node("Relu", "a", "b").node("Add", "a b", "y").model("y"), ErrUnsupported, "branches"},
		{"hidden values as output", base().node("Gemm", "x w1 b1", "a").node("Relu", "a", "y").model("a", "y"), ErrUnsupported, `"a"`},
		{"softmax inside", base().node("Gemm", "x w1", "a").node("Softmax", "a", "b").node("Gemm", "b w2", "y").model("y"), ErrUnsupported, "softmax"},
		{"softmax over samples", base().node("Gemm", "x w1", "a").node("Softmax", "a", "y", "axis", 0).model("y"), ErrUnsupported, "axis 0"},
		{"activation first", base().node("Relu", "x", "y").model("y"), ErrUnsupported, "no layer"},
		{"two activations", base().node("Gemm", "x w1", "a").node("Relu", "a", "b").node("Tanh", "b", "y").model("y"), ErrUnsupported, "no layer"},
		{"scaling at the end", base().node("Gemm", "x w1", "a").node("Relu", "a", "b").node("Mul", "b b1", "y").model("y"), ErrUnsupported, "after the last"},
		{"no layers", base().node("Identity", "x", "y").model("y"), ErrUnsupported, "no layers"},
		{"images", newONNXFile(0, 1, 2, 2).layers().node("MatMul", "x w1", "y").model("y"), ErrUnsupported, "4 dimensions"},
		{"weights first", base().node("MatMul", "w1 x", "y").model("y"), ErrUnsupported, "weights come first"},
		{"transposed input", base().node("Gemm", "x w1", "y", "transA", 1).model("y"), ErrUnsupported, "transposed"},
		{"vector as weights", base().node("MatMul", "x b1", "y").model("y"), ErrUnsupported, "shape"},
		{"division by input", base().node("Div", "b1 x", "a").node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "division"},
		{"multiplied by 0", base().constant("c", onnxFloat, []float64{0}).node("Mul", "x c", "a").node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "constant 0"},
		{"constant with rows", base().node("Add", "x w1", "a").node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "shape"},
		{"constant for another size", base().constant("c", onnxFloat, []float64{1, 2, 3}, 3).node("Add", "x c", "a").node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "3 values"},
		{"other shape", base().constant("s", onnxInt64, []float64{2, -1}, 2).node("Reshape", "x s", "a").node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "shape"},
		{"dropout while predicting", base().constant("r", onnxFloat, []float64{0.5}).constant("on", 9, []float64{1}).node("Gemm", "x w1", "a").node("Dropout", "a r on", "y").model("y"), ErrUnsupported, "training mode"},
		{"cast to integers", base().node("Cast", "x", "a", "to", onnxInt64).node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "type 7"},
		{"scaler for another size", base().node("ai.onnx.ml:Scaler", "x", "a", "scale", []float32{1, 2, 3}).node("Gemm", "a w1", "y").model("y"), ErrModel, "3 values"},
		{"scaler with NaN", base().node("ai.onnx.ml:Scaler", "x", "a", "scale", []float32{float32(math.NaN())}).node("Gemm", "a w1", "y").model("y"), ErrUnsupported, "scale"},
		{"other slope", base().node("Gemm", "x w1", "a").node("LeakyRelu", "a", "y", "alpha", float32(0.2)).model("y"), ErrUnsupported, "slope 0.2"},
		{"other alpha", base().node("Gemm", "x w1", "a").node("Elu", "a", "y", "alpha", float32(2)).model("y"), ErrUnsupported, "alpha 2"},
		{"approximate GELU", base().node("Gemm", "x w1", "a").node("Gelu", "a", "y", "approximate", "tanh").model("y"), ErrUnsupported, "tanh"},
		{"almost SiLU", base().node("Gemm", "x w1", "a").node("Sigmoid", "a", "b").node("Mul", "a b", "c").node("Mul", "c b", "y").model("y"), ErrUnsupported, "branches"},
		{"almost GELU", base().constant("c", onnxFloat, []float64{0.7}).constant("one", onnxFloat, []float64{1}).node("Gemm", "x w1", "a").
			node("Mul", "a c", "b").node("Erf", "b", "d").node("Add", "d one", "e").node("Mul", "a e", "y").model("y"), ErrUnsupported, "branches"},
		{"gated input", base().node("Sigmoid", "x", "b").node("Mul", "x b", "y").model("y"), ErrUnsupported, "no layer"},
		{"batch normalization while training", base().node("BatchNormalization", "x b1 b1 b1 b1", "y", "training_mode", 1).model("y"), ErrUnsupported, "BatchNormalization"},
		{"negative variance", base().node("BatchNormalization", "x b1 b1 b1 b1", "y").model("y"), ErrModel, "variance"},
		{"batch normalization of another size", base().constant("c", onnxFloat, []float64{1, 2, 3}, 3).node("BatchNormalization", "x c c c c", "y").model("y"), ErrModel, "shape"},
		{"probit", newONNXFile(0, 2).node("ai.onnx.ml:LinearRegressor", "x", "y", "coefficients", []float32{1, 2}, "intercepts", []float32{3}, "post_transform", "PROBIT").model("y"), ErrUnsupported, "PROBIT"},
		{"coefficients that do not fit", newONNXFile(0, 2).node("ai.onnx.ml:LinearRegressor", "x", "y", "coefficients", []float32{1, 2, 3}, "intercepts", []float32{3, 4}).model("y"), ErrModel, "3 coefficients"},
		{"infinite coefficient", newONNXFile(0, 2).node("ai.onnx.ml:LinearRegressor", "x", "y", "coefficients", []float32{1, float32(math.Inf(1))}, "intercepts", []float32{3}).model("y"), ErrModel, "finite"},
		{"layer after a classifier", newONNXFile(0, 2).layers().node("ai.onnx.ml:LinearClassifier", "x", "l p", "coefficients", []float32{-1, -2, 1, 2}, "intercepts", []float32{-1, 1}, "post_transform", "LOGISTIC").
			node("Gemm", "p w2", "y").model("y"), ErrUnsupported, "after a classifier"},
		{"normalizer that matters", base().node("Gemm", "x w1", "a").node("Sigmoid", "a", "p").node("ai.onnx.ml:Normalizer", "p", "y", "norm", "L1").model("y"), ErrUnsupported, "Normalizer"},
		{"text as weights", base().constant("c", 8, nil, 2, 2).node("Gemm", "x c", "y").model("y"), ErrUnsupported, "type 8"},
		{"classes in another order", base().constant("one", onnxFloat, []float64{1}).node("Gemm", "x w1", "a").node("Sigmoid", "a", "p").
			node("Sub", "one p", "q").node("Concat", "p q", "y", "axis", 1).model("y"), ErrUnsupported, "branches"},
		{"something else with labels", base().node("Gemm", "x w1", "a").node("ArgMax", "a", "l").node("Conv", "l", "y").model("y"), ErrUnsupported, "Conv"},
		{"another output", base().node("Gemm", "x w1", "y").node("RandomNormal", "", "z").model("y", "z"), ErrUnsupported, `"z"`},

		{"empty file", nil, ErrModel, "no graph"},
		{"not ONNX", []byte("hello, this is not a model"), ErrModel, ""},
		{"cut off", base().node("Gemm", "x w1", "y").model("y")[:50], ErrModel, "cut off"},
		{"no outputs", base().node("Gemm", "x w1", "y").model(), ErrModel, "no outputs"},
		{"defined twice", base().node("Gemm", "x w1", "y").node("Relu", "y", "y").model("y"), ErrModel, "twice"},
		{"circle", base().node("Gemm", "x w1", "a").node("Relu", "a", "x").model("a"), ErrModel, "twice"},
		{"too few values", base().constant("c", onnxFloat, []float64{1}, 2, 2).node("Gemm", "x c", "y").model("y"), ErrModel, "1 values"},
		{"huge shape", base().constant("c", onnxFloat, []float64{1}, 1<<30, 1<<30).node("Gemm", "x c", "y").model("y"), ErrModel, "shape"},
		{"negative shape", base().constant("c", onnxFloat, []float64{1}, -1, -1).node("Gemm", "x c", "y").model("y"), ErrModel, "shape"},
		{"NaN", base().constant("c", onnxFloat, []float64{math.NaN(), 1}, 2, 1).node("Gemm", "x c", "y").model("y"), ErrModel, "NaN"},
		{"weights for another size", base().constant("c", onnxFloat, []float64{1, 2, 3}, 3, 1).node("Gemm", "x c", "y").model("y"), ErrModel, "3 values"},
		{"no weights", base().node("Gemm", "x", "y").model("y"), ErrModel, "missing"},
		{"too large after scaling", base().constant("c", onnxDouble, []float64{1e200}).constant("w", onnxDouble, []float64{1e200, 1}, 2, 1).
			node("Gemm", "x w", "a").node("Mul", "a c", "b").node("Relu", "b", "y").model("y"), ErrModel, "too large"},
	} {
		nn, err := ImportONNX(bytes.NewReader(tt.file))
		if !errors.Is(err, tt.want) || nn != nil {
			t.Errorf("%s: got %v, %v, want %v", tt.name, nn, err, tt.want)
			continue
		}
		if !strings.Contains(err.Error(), tt.text) {
			t.Errorf("%s: error %q does not mention %q", tt.name, err, tt.text)
		}
		if errors.Is(err, ErrModel) && errors.Is(err, ErrUnsupported) {
			t.Errorf("%s: error is both ErrModel and ErrUnsupported", tt.name)
		}
	}
	if _, err := ImportONNX(iotest.ErrReader(io.ErrClosedPipe)); !errors.Is(err, io.ErrClosedPipe) {
		t.Errorf("read error: %v, want ErrClosedPipe", err)
	}
}

func TestWithOutput(t *testing.T) {
	nn := identity(2, Linear)
	got, err := nn.WithOutput(Softmax)
	if err != nil {
		t.Fatal(err)
	}
	if out := mustPredict(t, got, math.Log(1), math.Log(3)); !near(out, []float64{0.25, 0.75}) {
		t.Errorf("Predict = %v, want 0.25 and 0.75", out)
	}
	if out := mustPredict(t, nn, 1, 3); !near(out, []float64{1, 3}) {
		t.Errorf("the original changed: Predict = %v", out)
	}
	for name, f := range map[string]func() (*Network, error){
		"not linear":         func() (*Network, error) { return got.WithOutput(Sigmoid) },
		"unknown activation": func() (*Network, error) { return nn.WithOutput("step") },
		"target scaling": func() (*Network, error) {
			return mustNew(t, Config{Inputs: 1, Layers: []Layer{{1, Linear}},
				TargetScaling: Scaling{Offsets: []float64{1}, Scales: []float64{2}}}).WithOutput(Sigmoid)
		},
	} {
		if nn, err := f(); !errors.Is(err, ErrConfig) || nn != nil {
			t.Errorf("%s: got %v, %v, want ErrConfig", name, nn, err)
		}
	}
}

// FuzzImportONNX checks that ImportONNX never panics, and that whatever it
// accepts can be used and saved.
func FuzzImportONNX(f *testing.F) {
	f.Add(newONNXFile(0, 2).layers().node("Gemm", "x w1 b1", "a").node("Relu", "a", "b").node("Gemm", "b w2 b2", "y").model("y"))
	f.Add(newONNXFile(0, 2).layers().constant("one", onnxFloat, []float64{1}).node("Sub", "x b1", "x1").node("Div", "x1 b1", "x2").
		node("MatMul", "x2 w1", "a").node("Add", "a b1", "b").node("MatMul", "b w2", "c").node("Sigmoid", "c", "p").
		node("Sub", "one p", "q").node("Concat", "q p", "y", "axis", 1).node("ArgMax", "y", "l").model("y", "l"))
	f.Add(newONNXFile(0, 1, 2).layers().constant("s", onnxInt64, []float64{-1, 2}, 2).node("Reshape", "x s", "a").
		node("Dropout", "a", "b").node("Gemm", "b w1", "c").node("Mul", "c b1", "d").node("Softmax", "d", "y").model("y"))
	f.Fuzz(func(t *testing.T, data []byte) {
		nn, err := ImportONNX(bytes.NewReader(data))
		if err != nil {
			if !errors.Is(err, ErrModel) && !errors.Is(err, ErrUnsupported) {
				t.Fatalf("err = %v, want ErrModel or ErrUnsupported", err)
			}
			return
		}
		if _, err := nn.Predict(make([]float64, nn.inputs)); err != nil && !errors.Is(err, ErrValue) {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := nn.Save(&buf); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(&buf); err != nil {
			t.Fatal(err)
		}
	})
}
