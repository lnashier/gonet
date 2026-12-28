//go:build !purego

package onnx

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestDots compares the instruction for bytes with the loops for 32-bit numbers.
// Both must give the same, to the last bit: the sums are integers.
func TestDots(t *testing.T) {
	if !useDots {
		t.Skip("the processor does not have the instruction")
	}
	defer func() { useDots = true }()
	rng := rand.New(rand.NewPCG(1, 30))
	compare := func(name string, data []byte, inputs map[string]Tensor) {
		t.Helper()
		var want Tensor
		for _, dots := range []bool{false, true} {
			useDots = dots
			m := mustLoad(t, data)
			used := false
			for _, c := range m.constants {
				used = used || c.prepared != nil && c.prepared.dots != nil
			}
			if used != dots {
				t.Fatalf("%s: uses the instruction: %v, want %v", name, used, dots)
			}
			for _, cores := range []int{1, 5} {
				withCores(cores, func() {
					out, err := m.Run(t.Context(), inputs)
					if err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					if want.floats == nil {
						want = out["y"]
					} else if got := out["y"]; !slices.Equal(got.shape, want.shape) || !sameBits(got.floats, want.floats) {
						t.Fatalf("%s: different results on %d cores", name, cores)
					}
				})
			}
		}
	}
	names := map[kind]string{byteKind: "uint8", signedKind: "int8"}
	shapeOf := func(shape []int) []uint64 {
		var s []uint64
		for _, d := range shape {
			s = append(s, uint64(d))
		}
		return s
	}
	for _, kinds := range [][2]kind{{byteKind, signedKind}, {byteKind, byteKind}, {signedKind, signedKind}, {signedKind, byteKind}} {
		for _, shape := range [][]int{{1, 5}, {7}, {9, 37}, {3, 2, 8}, {2, 70, 256}} {
			inner, columns := shape[len(shape)-1], 12+rng.IntN(40)
			rows := product(shape) / inner
			for _, scale := range []Tensor{Floats([]float32{0.013}, []int{}...), Floats(randomFloats(rng, columns)), Floats(randomFloats(rng, rows), rows, 1)} {
				if len(shape) != 2 && len(scale.shape) == 2 {
					continue
				}
				weights, _ := randomBytes(rng, kinds[1], inner*columns)
				zero, _ := randomBytes(rng, kinds[1], 1)
				_, x := randomBytes(rng, kinds[0], product(shape))
				_, zx := randomBytes(rng, kinds[0], 1)
				compare(fmt.Sprintf("%v times %d, %v, scales %v", shape, columns, kinds, scale.shape),
					newFile("x:"+names[kinds[0]], "zx:"+names[kinds[0]], "scale:float").constant("w", weights, onnxKind[kinds[1]], uint64(inner), uint64(columns)).
						constant("zw", zero, onnxKind[kinds[1]]).step("m = MatMulInteger(x, w, zx, zw)").step("c = Cast:to=1(m)").step("y = Mul(c, scale)").build("y"),
					map[string]Tensor{"x": Ints(x, shape...), "zx": Ints(zx), "scale": scale})
			}
		}
		for _, c := range []struct {
			filters, channels, size, groups int
			settings                        string
		}{
			{8, 3, 1, 1, ""},
			{20, 5, 1, 1, ";strides=2,2"},
			{17, 4, 3, 1, ";pads=1,1,1,1"},
			{32, 6, 3, 2, ";pads=2,0,1,3;strides=2,1;dilations=1,2"},
			{9, 7, 5, 1, ";strides=3,3"},
		} {
			for _, scale := range []Tensor{Floats([]float32{0.013}), Floats(randomFloats(rng, c.filters), c.filters, 1, 1)} {
				shape := []int{c.filters, c.channels / c.groups, c.size, c.size}
				weights, _ := randomBytes(rng, kinds[1], product(shape))
				zero, _ := randomBytes(rng, kinds[1], 1)
				_, x := randomBytes(rng, kinds[0], 2*c.channels*23*19)
				_, zx := randomBytes(rng, kinds[0], 1)
				compare(fmt.Sprintf("%+v, %v, scales %v", c, kinds, scale.shape),
					newFile("x:"+names[kinds[0]], "zx:"+names[kinds[0]], "scale:float").constant("w", weights, onnxKind[kinds[1]], shapeOf(shape)...).
						constant("zw", zero, onnxKind[kinds[1]]).step(fmt.Sprintf("m = ConvInteger:group=%d%s(x, w, zx, zw)", c.groups, c.settings)).
						step("c = Cast:to=1(m)").step("y = Mul(c, scale)").build("y"),
					map[string]Tensor{"x": Ints(x, 2, c.channels, 23, 19), "zx": Ints(zx), "scale": scale})
			}
		}
	}

	// The operator Transpose turns bytes into ordinary integers.
	_, x := randomBytes(rng, signedKind, 6*9)
	weights, _ := randomBytes(rng, signedKind, 6*20)
	compare("after another operator", newFile("x:int8", "zx:int8", "scale:float").constant("w", weights, 3, 6, 20).constant("zw", []byte{3}, 3).
		step("t = Transpose(x)").step("m = MatMulInteger(t, w, zx, zw)").step("c = Cast:to=1(m)").step("y = Mul(c, scale)").build("y"),
		map[string]Tensor{"x": Ints(x, 6, 9), "zx": Ints([]int64{-5}), "scale": Floats([]float32{2})})
}

// TestLargestDots checks that the largest possible sums fit into 32 bits.
func TestLargestDots(t *testing.T) {
	if !useDots {
		t.Skip("the processor does not have the instruction")
	}
	const columns = 13
	for _, c := range []struct{ x, zx, w, zw uint8 }{{255, 0, 255, 0}, {255, 0, 0, 255}, {0, 255, 0, 255}, {0, 255, 255, 0}} {
		m := mustLoad(t, newFile("x:uint8", "zx:uint8", "scale:float").constant("w", slices.Repeat([]byte{c.w}, maxDots*columns), 2, maxDots, columns).
			constant("zw", []byte{c.zw}, 2).step("m = MatMulInteger(x, w, zx, zw)").step("c = Cast:to=1(m)").step("y = Mul(c, scale)").build("y"))
		out, err := m.Run(t.Context(), map[string]Tensor{"x": Ints(slices.Repeat([]int64{int64(c.x)}, maxDots), 1, maxDots), "zx": Ints([]int64{int64(c.zx)}), "scale": Floats([]float32{1})})
		if err != nil {
			t.Fatal(err)
		}
		want := float32((int64(c.x) - int64(c.zx)) * (int64(c.w) - int64(c.zw)) * maxDots)
		for _, v := range out["y"].Floats() {
			if v != want {
				t.Fatalf("%+v: got %v, want %v", c, v, want)
			}
		}
	}
}

// TestWithoutDots repeats the tests for 8-bit integers as on processors without
// the instruction.
func TestWithoutDots(t *testing.T) {
	defer func(dots bool) { useDots = dots }(useDots)
	useDots = false
	t.Run("MatMulInteger", TestMatMulInteger)
	t.Run("ConvInteger", TestConvInteger)
}
