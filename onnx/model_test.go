package onnx

import (
	"bytes"
	"context"
	"errors"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/iotest"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/internal/onnxfile"
)

// file builds a model from lines such as "y = Add(x, one)". Inputs are given as
// "name:kind:shape", where a size of 0 may vary.
type file struct{ graph, model onnxfile.Message }

func newFile(inputs ...string) *file {
	f := &file{}
	for _, in := range inputs {
		f.graph.Bytes(11, value(in))
	}
	return f
}

func value(description string) onnxfile.Message {
	parts := strings.Split(description, ":")
	var v, kind, tensor, shape onnxfile.Message
	v.Text(1, parts[0])
	if len(parts) < 2 {
		return v
	}
	tensor.Integer(1, map[string]uint64{"float": 1, "uint8": 2, "int8": 3, "int": 7, "bool": 9}[parts[1]])
	if len(parts) > 2 {
		for _, c := range parts[2] {
			var d onnxfile.Message
			if c != '0' {
				d.Integer(1, uint64(c-'0'))
			}
			shape.Bytes(1, d)
		}
		tensor.Bytes(2, shape)
	}
	kind.Bytes(1, tensor)
	v.Bytes(2, kind)
	return v
}

func (f *file) constant(name string, data []byte, kind uint64, dims ...uint64) *file {
	var t onnxfile.Message
	for _, d := range dims {
		t.Integer(1, d)
	}
	t.Integer(2, kind)
	t.Text(8, name)
	t.Bytes(9, data)
	f.graph.Bytes(5, t)
	return f
}

// step adds a node. Settings follow the operator's name, as in
// "y = Conv:group=2;strides=2,1(x, w)". A single number is a number, more are a
// list, and [2] is a list with one. Anything else is a text.
func (f *file) step(line string) *file {
	outputs, call, _ := strings.Cut(line, " = ")
	operator, inputs, _ := strings.Cut(strings.TrimSuffix(call, ")"), "(")
	operator, settings, _ := strings.Cut(operator, ":")
	var n onnxfile.Message
	for _, setting := range strings.Split(settings, ";") {
		name, value, ok := strings.Cut(setting, "=")
		if !ok {
			continue
		}
		var a onnxfile.Message
		a.Text(1, name)
		list := strings.Split(strings.Trim(value, "[]"), ",")
		if _, err := strconv.Atoi(list[0]); err != nil {
			a.Text(4, value)
			a.Integer(20, 3)
		} else if len(list) == 1 && value[0] != '[' {
			v, _ := strconv.Atoi(value)
			a.Integer(3, uint64(v))
			a.Integer(20, 2)
		} else {
			for _, s := range list {
				v, _ := strconv.Atoi(s)
				a.Integer(8, uint64(v))
			}
			a.Integer(20, 7)
		}
		n.Bytes(5, a)
	}
	for _, name := range strings.Split(inputs, ", ") {
		n.Text(1, name)
	}
	for _, name := range strings.Split(outputs, ", ") {
		n.Text(2, name)
	}
	n.Text(3, "the "+operator)
	if domain, name, ok := strings.Cut(operator, "."); ok {
		n.Text(7, domain)
		operator = name
	}
	n.Text(4, operator)
	f.graph.Bytes(1, n)
	return f
}

func (f *file) build(outputs ...string) []byte { return f.buildVersion(17, outputs...) }

// buildVersion is build for a version of the ONNX operators.
func (f *file) buildVersion(version uint64, outputs ...string) []byte {
	graph := append(onnxfile.Message(nil), f.graph...)
	for _, out := range outputs {
		graph.Bytes(12, value(out))
	}
	var opset, model onnxfile.Message
	opset.Integer(2, version)
	model.Bytes(8, opset)
	model.Bytes(7, graph)
	return model
}

func mustLoad(t testing.TB, data []byte) *Model {
	t.Helper()
	m, err := Load(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestRun(t *testing.T) {
	m := mustLoad(t, newFile("x:float:02", "ids:int:0", "w:float").
		constant("two", []byte{0, 0, 0, 0x40}, 1).
		step("a = MatMul(x, w)").step("unused = Relu(a)").step("b = Mul(a, two)").step("c = Gather(b, ids)").
		build("c:float:00", "two:float:", "b"))
	if got, want := m.Inputs(), []Value{{"x", []int{-1, 2}, false}, {"ids", []int{-1}, true}, {"w", nil, false}}; !reflect.DeepEqual(got, want) {
		t.Errorf("Inputs = %v, want %v", got, want)
	}
	if got := m.Outputs(); len(got) != 3 || got[0].Name != "c" {
		t.Errorf("Outputs = %v", got)
	}

	// Many goroutines with different inputs must not disturb each other.
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Go(func() {
			v := float32(i)
			outputs, err := m.Run(t.Context(), map[string]Tensor{
				"x":   Floats([]float32{1, 2, 3, v}, 2, 2),
				"ids": Ints([]int64{1, -1, 0}),
				"w":   Floats([]float32{10, 1}),
			})
			if err != nil {
				t.Error(err)
				return
			}
			if got, want := outputs["c"].Floats(), []float32{2 * (30 + v), 2 * (30 + v), 24}; !reflect.DeepEqual(got, want) {
				t.Errorf("c = %v, want %v", got, want)
			}
			if got := outputs["two"]; got.Floats()[0] != 2 || len(got.Shape()) != 0 || got.Ints() != nil {
				t.Errorf("two = %v", got)
			}
		})
	}
	wg.Wait()
}

func TestRunRejects(t *testing.T) {
	m := mustLoad(t, newFile("x:float:02", "ids:int:0").step("y = Gather(x, ids)").build("y"))
	x, ids := Floats([]float32{1, 2}, 1, 2), Ints([]int64{0})
	for name, tt := range map[string]struct {
		inputs map[string]Tensor
		want   error
	}{
		"missing input":      {map[string]Tensor{"x": x}, gonet.ErrShape},
		"unknown input":      {map[string]Tensor{"x": x, "ids": ids, "z": x}, gonet.ErrShape},
		"wrong kind":         {map[string]Tensor{"x": x, "ids": Floats([]float32{0})}, gonet.ErrShape},
		"wrong size":         {map[string]Tensor{"x": Floats([]float32{1, 2, 3}, 1, 3), "ids": ids}, gonet.ErrShape},
		"wrong dimensions":   {map[string]Tensor{"x": Floats([]float32{1, 2}), "ids": ids}, gonet.ErrShape},
		"too few values":     {map[string]Tensor{"x": Floats([]float32{1}, 1, 2), "ids": ids}, gonet.ErrShape},
		"negative size":      {map[string]Tensor{"x": Floats([]float32{1, 2}, -1, -2), "ids": ids}, gonet.ErrShape},
		"huge size":          {map[string]Tensor{"x": Floats(nil, math.MaxInt, 2), "ids": ids}, gonet.ErrShape},
		"empty tensor":       {map[string]Tensor{"x": {}, "ids": ids}, gonet.ErrShape},
		"index out of range": {map[string]Tensor{"x": x, "ids": Ints([]int64{1})}, gonet.ErrValue},
	} {
		if got, err := m.Run(t.Context(), tt.inputs); !errors.Is(err, tt.want) || got != nil {
			t.Errorf("%s: got %v, %v, want %v", name, got, err, tt.want)
		}
	}
}

func TestLoadRejects(t *testing.T) {
	for _, tt := range []struct {
		name string
		file []byte
		want error
		text string
	}{
		{"missing operators", newFile("x").step("a = LSTM(x)").step("b = com.example.Relu(a)").step("c = Conv(b)").step("y = Abs(c)").build("y"),
			gonet.ErrUnsupported, "operators Abs, LSTM, com.example.Relu"},
		{"unknown value", newFile("x").step("y = Relu(z)").build("y"), gonet.ErrModel, `"z"`},
		{"wrong order", newFile("x").step("y = Relu(z)").step("z = Relu(x)").build("y"), gonet.ErrModel, `"z"`},
		{"unknown output", newFile("x").step("y = Relu(x)").build("z"), gonet.ErrModel, `"z"`},
		{"no outputs", newFile("x").step("y = Relu(x)").build(), gonet.ErrModel, "no outputs"},
		{"text constant", newFile("x").constant("c", nil, 8, 0).step("y = Add(x, c)").build("y"), gonet.ErrUnsupported, "type 8"},
		{"cut off constant", newFile("x").constant("c", []byte{1}, 1, 1).step("y = Add(x, c)").build("y"), gonet.ErrModel, "bytes"},
		{"concat without axis", newFile("x").step("y = Concat(x, x)").build("y"), gonet.ErrModel, "attribute"},
		{"not a model", []byte("hello"), gonet.ErrModel, ""},
	} {
		m, err := Load(bytes.NewReader(tt.file))
		if !errors.Is(err, tt.want) || m != nil {
			t.Errorf("%s: got %v, want %v", tt.name, err, tt.want)
		} else if !strings.Contains(err.Error(), tt.text) {
			t.Errorf("%s: error %q does not mention %q", tt.name, err, tt.text)
		}
	}
	if _, err := Load(iotest.ErrReader(io.ErrClosedPipe)); !errors.Is(err, io.ErrClosedPipe) {
		t.Errorf("read error: %v", err)
	}
}

func TestLoadFile(t *testing.T) {
	name := filepath.Join(t.TempDir(), "model.onnx")
	if _, err := LoadFile(name); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing file: %v", err)
	}
	if err := os.WriteFile(name, newFile("x").step("y = Relu(x)").build("y"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFile(name); err != nil {
		t.Error(err)
	}
	if err := os.WriteFile(name, []byte("damaged"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFile(name); !errors.Is(err, gonet.ErrModel) || !strings.Contains(err.Error(), name) {
		t.Errorf("damaged file: %v, want ErrModel and the name", err)
	}
}

func TestRunNaN(t *testing.T) {
	m := mustLoad(t, newFile("x:float").constant("one", []byte{0, 0, 0x80, 0x3f}, 1).step("y = Add(x, one)").step("z = Sub(x, x)").build("y", "z"))
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for text, x := range map[string]float32{`input "x"`: nan, `output "z"`: inf} { // infinity minus infinity is NaN
		out, err := m.Run(t.Context(), map[string]Tensor{"x": Floats([]float32{1, x})})
		if !errors.Is(err, gonet.ErrValue) || !strings.Contains(err.Error(), text) || out != nil {
			t.Errorf("%v: got %v, %v, want ErrValue that mentions %s", x, out, err, text)
		}
	}
	m = mustLoad(t, newFile("x:float").step("y = Relu(x)").build("y"))
	if out, err := m.Run(t.Context(), map[string]Tensor{"x": Floats([]float32{inf, -inf})}); err != nil || out["y"].Floats()[0] != inf {
		t.Errorf("infinity: got %v, %v", out, err)
	}
}

// doneAfter is a context that is done after some calls of Err.
type doneAfter struct {
	context.Context
	calls int
}

func (c *doneAfter) Err() error {
	if c.calls--; c.calls < 0 {
		return context.Canceled
	}
	return nil
}

func TestRunCancel(t *testing.T) {
	m := mustLoad(t, newFile("x:float").step("a = Relu(x)").step("b = Tanh(a)").step("y = Erf(b)").build("y"))
	x := map[string]Tensor{"x": Floats([]float32{1, 2})}
	for calls := range 3 {
		if out, err := m.Run(&doneAfter{t.Context(), calls}, x); err != context.Canceled || out != nil {
			t.Errorf("after %d steps: got %v, %v, want Canceled", calls, out, err)
		}
	}
	if _, err := m.Run(&doneAfter{t.Context(), 3}, x); err != nil {
		t.Errorf("done after the last step: got %v", err)
	}
}

// FuzzRun checks that no model makes Load or Run panic.
func FuzzRun(f *testing.F) {
	for _, files := range readCases(f) {
		f.Add(files["model.onnx"], int64(1), 2)
	}
	f.Add(newFile("x:float:0000", "w:float:0000").step("a = Conv:group=2;pads=1,0,2,1;strides=2,1;dilations=1,2(x, w)").step("b = Clip(a)").
		step("c = MaxPool:kernel_shape=2,3;ceil_mode=1;pads=1,1,0,1(b)").step("d = AveragePool:kernel_shape=3,2;auto_pad=SAME_LOWER(c)").
		step("e = GlobalAveragePool(d)").step("y = Flatten:axis=2(e)").build("y"), int64(1), 4)
	f.Add(newFile("x:float:02", "ids:int:0").step("a = MatMul(x, x)").step("b = Gather(a, ids)").step("s = Shape(b)").
		step("c = Expand(b, s)").step("d = Slice(c, ids, s)").step("y = Reshape(d, ids)").build("y"), int64(-1), 3)
	f.Add(newFile("x:float:0000", "s:float:4", "n:int:4").step("a = Resize:mode=linear(x, , s)").
		step("y = Resize:mode=cubic;coordinate_transformation_mode=align_corners;exclude_outside=1(a, , , n)").step("z = Resize:nearest_mode=ceil(y, , s)").build("z"), int64(2), 3)
	f.Add(newFile("x:float:0000").constant("w", make([]byte, 4*18*3), 1, 18, 1, 1, 3).constant("one", make([]byte, 4*18), 1, 18).
		step("a = Conv:group=2;pads=1,1,1,1(x, w)").step("b = BatchNormalization(a, one, one, one, one)").step("y = Relu(b)").build("y"), int64(1), 2)
	f.Add(newFile("x:float:00", "n:int:2", "axis:int:1").step("a, b = Split(x, n)").step("c = Tile(a, n)").step("d = CumSum:reverse=1(c, axis)").
		step("e, y = Split:axis=1(d)").build("y", "b"), int64(1), 2)
	f.Add(newFile("x:float:00", "s:float:").constant("w", make([]byte, 40*40), 3, 40, 40).constant("z", []byte{3}, 3).
		step("q, qs, qz = DynamicQuantizeLinear(x)").step("m = MatMulInteger(q, w, qz, z)").step("c = Cast:to=1(m)").step("y = Mul(c, qs)").
		step("g = Gather(w, m)").step("d = DequantizeLinear(g, s, z)").build("y", "d"), int64(1), 5)
	maxValues = 1 << 12
	f.Fuzz(func(t *testing.T, data []byte, number int64, size int) {
		m, err := Load(bytes.NewReader(data))
		if err != nil {
			if !errors.Is(err, gonet.ErrModel) && !errors.Is(err, gonet.ErrUnsupported) {
				t.Fatal(err)
			}
			return
		}
		if len(m.steps) > 50 {
			return // could take long
		}
		inputs := map[string]Tensor{}
		for _, in := range m.Inputs() {
			shape := in.Shape
			for i, d := range shape {
				if d < 0 {
					shape[i] = size & 7
				}
			}
			n, err := sizeOf(shape)
			if err != nil {
				return
			}
			input := Tensor{shape: shape, kind: intKind, ints: make([]int64, n)}
			if !in.Ints {
				input = Tensor{shape: shape, floats: make([]float32, n)}
			}
			for i := range n {
				if in.Ints {
					input.ints[i] = number
				} else {
					input.floats[i] = float32(number)
				}
			}
			inputs[in.Name] = input
		}
		outputs, err := m.Run(t.Context(), inputs)
		if err != nil {
			return
		}
		for name, out := range outputs {
			if err := out.check(); err != nil {
				t.Errorf("output %s: %v", name, err)
			}
		}
	})
}
