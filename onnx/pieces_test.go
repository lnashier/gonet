package onnx

import (
	"errors"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/lnashier/gonet"
)

// TestTile finds every value of the result in the original by itself.
func TestTile(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 24))
	m := mustLoad(t, newFile("x:float", "repeats:int").step("y = Tile(x, repeats)").build("y"))
	for range 300 {
		rank := rng.IntN(5)
		shape, repeats, to := make([]int, rank), make([]int64, rank), make([]int, rank)
		for i := range shape {
			shape[i], repeats[i] = 1+rng.IntN(3), int64(rng.IntN(4))
			to[i] = shape[i] * int(repeats[i])
		}
		x := Tensor{shape: shape, floats: randomFloats(rng, product(shape))}
		out, err := m.Run(t.Context(), map[string]Tensor{"x": x, "repeats": Ints(repeats)})
		if err != nil {
			t.Fatal(err)
		}
		want := make([]float32, product(to))
		for i := range want {
			at, rest, step := 0, i, 1
			for d := rank - 1; d >= 0; d-- {
				at += rest % to[d] % shape[d] * step
				rest /= to[d]
				step *= shape[d]
			}
			want[i] = x.floats[at]
		}
		if err := same(out["y"], Tensor{shape: to, floats: want}, 0); err != nil {
			t.Fatalf("%v of shape %v: %v", repeats, shape, err)
		}
	}
	out, err := mustLoad(t, newFile("x:int", "repeats:int").step("y = Tile(x, repeats)").build("y")).
		Run(t.Context(), map[string]Tensor{"x": Ints([]int64{1, 2}), "repeats": Ints([]int64{2})})
	if err != nil {
		t.Fatal(err)
	}
	if err := same(out["y"], Ints([]int64{1, 2, 1, 2}), 0); err != nil {
		t.Error(err)
	}
}

func TestPieces(t *testing.T) {
	x := Floats([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
	f := newFile("x:float", "sizes:int").step("a, b = Split(x, sizes)").step("c, d = Split:axis=-1(x)").step("e = Tanh(b)")
	out, err := mustLoad(t, f.build("a", "b", "c", "d", "e")).Run(t.Context(), map[string]Tensor{"x": x, "sizes": Ints([]int64{1, 2})})
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]Tensor{
		"a": Floats([]float32{1, 2}, 1, 2), "b": Floats([]float32{3, 4, 5, 6}, 2, 2),
		"c": Floats([]float32{1, 3, 5}, 3, 1), "d": Floats([]float32{2, 4, 6}, 3, 1),
	} {
		if err := same(out[name], want, 0); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	// Adding to one piece must not write over the next.
	if a := out["a"].Floats(); cap(a) != len(a) {
		t.Error("a piece reaches into the next one")
	}

	// Before version 13, the sizes were an attribute.
	old, err := mustLoad(t, newFile("x:float").step("a, b = Split:split=2,1(x)").buildVersion(11, "b")).Run(t.Context(), map[string]Tensor{"x": x})
	if err != nil {
		t.Fatal(err)
	}
	if err := same(old["b"], Floats([]float32{5, 6}, 1, 2), 0); err != nil {
		t.Error(err)
	}
}

func TestPieceErrors(t *testing.T) {
	inputs := map[string]Tensor{
		"x": Floats(make([]float32, 6), 3, 2), "one": Ints([]int64{3}), "long": Ints([]int64{2, 2}), "short": Ints([]int64{1, 1}),
		"negative": Ints([]int64{4, -1}), "huge": Ints([]int64{1 << 27, 1 << 27}), "yes": {shape: []int{1}, kind: boolKind, ints: []int64{1}}, "zero": Ints([]int64{0}),
	}
	for step, want := range map[string]error{
		"y, z = Split(x)":           gonet.ErrShape, // 3 rows in 2 equal pieces
		"y, z = Split:axis=2(x)":    gonet.ErrShape,
		"y, z = Split(x, one)":      gonet.ErrShape,
		"y, z = Split(x, long)":     gonet.ErrShape,
		"y, z = Split(x, short)":    gonet.ErrShape,
		"y, z = Split(x, negative)": gonet.ErrShape,
		"y, z = Split(x, x)":        gonet.ErrModel,
		"y = Tile(x, one)":          gonet.ErrShape,
		"y = Tile(x, negative)":     gonet.ErrShape,
		"y = Tile(x, huge)":         gonet.ErrShape,
		"y = Tile(x, x)":            gonet.ErrModel,
		"y = CumSum(x, one)":        gonet.ErrShape,
		"y = CumSum(x, short)":      gonet.ErrShape,
		"y = CumSum(yes, zero)":     gonet.ErrModel,
	} {
		m := mustLoad(t, newFile("x:float", "one:int", "long:int", "short:int", "negative:int", "huge:int", "yes:bool", "zero:int").step(step).build("y"))
		if _, err := m.Run(t.Context(), inputs); !errors.Is(err, want) {
			t.Errorf("%s: got %v, want %v", step, err, want)
		}
	}
	if _, err := Load(strings.NewReader(string(newFile("x:float").step("y, z = Split:num_outputs=3(x)").build("y")))); !errors.Is(err, gonet.ErrModel) {
		t.Errorf("wrong num_outputs: got %v, want ErrModel", err)
	}
}
