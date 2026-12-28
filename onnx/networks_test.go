package onnx

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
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
