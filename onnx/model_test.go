package onnx

import (
	"archive/zip"
	"bytes"
	"errors"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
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
	tensor.Integer(1, map[string]uint64{"float": 1, "int": 7, "bool": 9}[parts[1]])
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

// step adds a node. A setting with an integer follows the operator's name, as in
// "y = Gemm:transB=1(a, b)".
func (f *file) step(line string) *file {
	outputs, call, _ := strings.Cut(line, " = ")
	operator, inputs, _ := strings.Cut(strings.TrimSuffix(call, ")"), "(")
	operator, setting, _ := strings.Cut(operator, ":")
	var n onnxfile.Message
	if name, number, ok := strings.Cut(setting, "="); ok {
		var a onnxfile.Message
		a.Text(1, name)
		a.Integer(3, uint64(number[0]-'0'))
		a.Integer(20, 2)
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

func (f *file) build(outputs ...string) []byte {
	graph := append(onnxfile.Message(nil), f.graph...)
	for _, out := range outputs {
		graph.Bytes(12, value(out))
	}
	var opset, model onnxfile.Message
	opset.Integer(2, 17)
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
			outputs, err := m.Run(map[string]Tensor{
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
		if got, err := m.Run(tt.inputs); !errors.Is(err, tt.want) || got != nil {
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
		{"missing operators", newFile("x").step("a = Conv(x)").step("b = com.example.Relu(a)").step("c = Conv(b)").step("y = Abs(c)").build("y"),
			gonet.ErrUnsupported, "operators Abs, Conv, com.example.Relu"},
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

// FuzzRun checks that no model makes Load or Run panic.
func FuzzRun(f *testing.F) {
	r, err := zip.OpenReader("testdata/operators.zip")
	if err != nil {
		f.Fatal(err)
	}
	defer r.Close()
	for _, entry := range r.File {
		if filepath.Base(entry.Name) != "model.onnx" {
			continue
		}
		content, err := entry.Open()
		if err != nil {
			f.Fatal(err)
		}
		data, err := io.ReadAll(content)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data, int64(1), 2)
	}
	f.Add(newFile("x:float:02", "ids:int:0").step("a = MatMul(x, x)").step("b = Gather(a, ids)").step("s = Shape(b)").
		step("c = Expand(b, s)").step("d = Slice(c, ids, s)").step("y = Reshape(d, ids)").build("y"), int64(-1), 3)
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
		outputs, err := m.Run(inputs)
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
