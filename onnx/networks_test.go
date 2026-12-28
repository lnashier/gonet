package onnx

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// network builds a model for images with random weights, which take as long as
// trained ones.
type network struct {
	*file
	rng   *rand.Rand
	names int
}

func (n *network) name() string {
	n.names++
	return fmt.Sprint("v", n.names)
}

func (n *network) add(step string, inputs string) string {
	name := n.name()
	n.step(name + " = " + step + "(" + inputs + ")")
	return name
}

func (n *network) weights(shape ...uint64) string {
	size, each := 1, 1
	for i, d := range shape {
		size *= int(d)
		if i > 0 {
			each *= int(d)
		}
	}
	values := randomFloats(n.rng, size)
	for i := range values {
		values[i] *= float32(math.Sqrt(2 / float64(each))) // keeps the size of the results
	}
	name := n.name()
	n.constant(name, bytesOf(values), 1, shape...)
	return name
}

func (n *network) convolution(x string, in, out, size, step, groups int) string {
	return n.add(fmt.Sprintf("Conv:group=%d;strides=%d,%d;pads=%d,%[4]d,%[4]d,%[4]d", groups, step, step, size/2),
		x+", "+n.weights(uint64(out), uint64(in/groups), uint64(size), uint64(size))+", "+n.weights(uint64(out)))
}

// residualNetwork has the size of ResNet-50.
func residualNetwork() []byte {
	n := &network{file: newFile("x:float"), rng: rand.New(rand.NewPCG(1, 17))}
	relu := func(x string) string { return n.add("Relu", x) }
	x := relu(n.convolution("x", 3, 64, 7, 2, 1))
	x = n.add("MaxPool:kernel_shape=3,3;strides=2,2;pads=1,1,1,1", x)
	in := 64
	for stage, blocks := range []int{3, 4, 6, 3} {
		width := 64 << stage
		for block := range blocks {
			step, shortcut := 1, x
			if block == 0 {
				step = min(2, stage+1)
				shortcut = n.convolution(x, in, 4*width, 1, step, 1)
			}
			y := relu(n.convolution(x, in, width, 1, 1, 1))
			y = relu(n.convolution(y, width, width, 3, step, 1))
			x = relu(n.add("Add", n.convolution(y, width, 4*width, 1, 1, 1)+", "+shortcut))
			in = 4 * width
		}
	}
	x = n.add("Flatten", n.add("GlobalAveragePool", x))
	n.step("y = Gemm:transB=1(" + x + ", " + n.weights(1000, uint64(in)) + ", " + n.weights(1000) + ")")
	return n.build("y")
}

// mobileNetwork has the size of MobileNetV2.
func mobileNetwork() []byte {
	n := &network{file: newFile("x:float").constant("zero", bytesOf([]float32{0}), 1).constant("six", bytesOf([]float32{6}), 1), rng: rand.New(rand.NewPCG(1, 18))}
	clip := func(x string) string { return n.add("Clip", x+", zero, six") }
	x := clip(n.convolution("x", 3, 32, 3, 2, 1))
	in := 32
	for _, s := range [][4]int{{1, 16, 1, 1}, {6, 24, 2, 2}, {6, 32, 3, 2}, {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1}} {
		for block := range s[2] {
			step, inner, y := 1, in*s[0], x
			if block == 0 {
				step = s[3]
			}
			if inner != in {
				y = clip(n.convolution(y, in, inner, 1, 1, 1))
			}
			y = clip(n.convolution(y, inner, inner, 3, step, inner))
			y = n.convolution(y, inner, s[1], 1, 1, 1)
			if step == 1 && in == s[1] {
				y = n.add("Add", x+", "+y)
			}
			x, in = y, s[1]
		}
	}
	x = n.add("Flatten", n.add("GlobalAveragePool", clip(n.convolution(x, in, 1280, 1, 1, 1))))
	n.step("y = Gemm:transB=1(" + x + ", " + n.weights(1000, 1280) + ", " + n.weights(1000) + ")")
	return n.build("y")
}

// languageNetwork has the matrices of a language model like all-MiniLM-L6-v2, but
// no attention.
func languageNetwork() []byte {
	n := &network{file: newFile("x:float"), rng: rand.New(rand.NewPCG(1, 20))}
	x := "x"
	dense := func(x string, in, out uint64) string {
		return n.add("Add", n.add("MatMul", x+", "+n.weights(in, out))+", "+n.weights(out))
	}
	for range 6 {
		for range 4 {
			x = dense(x, 384, 384)
		}
		x = dense(n.add("Relu", dense(x, 384, 1536)), 1536, 384)
	}
	n.step("y = Identity(" + x + ")")
	return n.build("y")
}

// quantized returns a model with 8-bit weights for matrices and filters, as the
// tools of onnxruntime write it.
func quantized(t testing.TB, data []byte) *Model {
	t.Helper()
	file, err := onnxfile.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	constant := func(name string, kind onnxfile.Kind, values []byte, dims ...int) {
		c, err := onnxfile.ParseTensor(tensorMessage(values, uint64(kind), dims))
		if err != nil {
			t.Fatal(err)
		}
		file.Constants[name] = c
	}
	var nodes []*onnxfile.Node
	for i, n := range file.Nodes {
		var c *onnxfile.Tensor
		if len(n.Inputs) > 1 {
			c = file.Constants[n.Inputs[1]]
		}
		if c == nil || n.Operator != "MatMul" && n.Operator != "Conv" || len(c.Dims) < 2 {
			nodes = append(nodes, n)
			continue
		}
		name := func(s string) string { return fmt.Sprintf("q%d.%s", i, s) }
		values, err := c.Float32s()
		if err != nil {
			t.Fatal(err)
		}
		// Weights of matrices become int8 with zero 0, and filters uint8.
		kind, zero := onnxfile.Int8, 0.0
		if n.Operator == "Conv" {
			kind, zero = onnxfile.Uint8, 120
		}
		largest := 0.0
		for _, v := range values {
			largest = max(largest, math.Abs(float64(v)))
		}
		scale := largest / 119
		bytes := make([]byte, len(values))
		for i, v := range values {
			bytes[i] = uint8(int(math.Round(float64(v)/scale) + zero))
		}
		constant(name("w"), kind, bytes, c.Dims...)
		constant(name("zero"), kind, []byte{uint8(zero)})
		constant(name("scale"), onnxfile.Float32, bytesOf([]float32{float32(scale)}))
		result := name("y")
		if len(n.Inputs) == 2 {
			result = n.Outputs[0]
		}
		nodes = append(nodes,
			&onnxfile.Node{Operator: "DynamicQuantizeLinear", Inputs: []string{n.Inputs[0]}, Outputs: []string{name("x"), name("sx"), name("zx")}},
			&onnxfile.Node{Operator: n.Operator + "Integer", Inputs: []string{name("x"), name("w"), name("zx"), name("zero")}, Outputs: []string{name("sum")}, Attributes: n.Attributes},
			&onnxfile.Node{Operator: "Cast", Inputs: []string{name("sum")}, Outputs: []string{name("cast")}, Attributes: map[string]*onnxfile.Attribute{"to": {Int: int(onnxfile.Float32)}}},
			&onnxfile.Node{Operator: "Mul", Inputs: []string{name("sx"), name("scale")}, Outputs: []string{name("both")}},
			&onnxfile.Node{Operator: "Mul", Inputs: []string{name("cast"), name("both")}, Outputs: []string{result}})
		if len(n.Inputs) == 3 {
			offsets, err := file.Constants[n.Inputs[2]].Float32s()
			if err != nil {
				t.Fatal(err)
			}
			shape := slices.Repeat([]int{1}, len(c.Dims))
			shape[1] = len(offsets)
			constant(name("offsets"), onnxfile.Float32, bytesOf(offsets), shape...)
			nodes = append(nodes, &onnxfile.Node{Operator: "Add", Inputs: []string{result, name("offsets")}, Outputs: n.Outputs})
		}
	}
	file.Nodes = nodes
	m, err := fromGraph(file)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func tensorMessage(data []byte, kind uint64, dims []int) []byte {
	var t onnxfile.Message
	for _, d := range dims {
		t.Integer(1, uint64(d))
	}
	t.Integer(2, kind)
	t.Bytes(9, data)
	return t
}

// BenchmarkBytes compares models with 32-bit and 8-bit weights.
func BenchmarkBytes(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 21))
	for _, n := range []struct {
		name  string
		data  []byte
		shape []int
	}{{"language", languageNetwork(), []int{1, 128, 384}}, {"MobileNetV2", mobileNetwork(), []int{1, 3, 224, 224}}} {
		x := map[string]Tensor{"x": Floats(randomFloats(rng, product(n.shape)), n.shape...)}
		for _, m := range []struct {
			name string
			*Model
		}{{"32", mustLoad(b, n.data)}, {"8", quantized(b, n.data)}} {
			b.Run(n.name+"/"+m.name, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := m.Run(b.Context(), x); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func BenchmarkImages(b *testing.B) {
	x := map[string]Tensor{"x": Floats(randomFloats(rand.New(rand.NewPCG(1, 19)), 3*224*224), 1, 3, 224, 224)}
	for _, n := range []struct {
		name  string
		build func() []byte
	}{{"ResNet-50", residualNetwork}, {"MobileNetV2", mobileNetwork}} {
		b.Run(n.name, func(b *testing.B) {
			m := mustLoad(b, n.build())
			b.ReportAllocs()
			for b.Loop() {
				if _, err := m.Run(b.Context(), x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
