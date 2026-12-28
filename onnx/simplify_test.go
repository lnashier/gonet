package onnx

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// operatorsOf returns the operators of a model after simplify.
func operatorsOf(t *testing.T, data []byte) string {
	t.Helper()
	file, err := onnxfile.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	simplify(file)
	var names []string
	for _, n := range file.Nodes {
		names = append(names, n.Operator)
	}
	return strings.Join(names, " ")
}

func TestSimplify(t *testing.T) {
	const size = 24
	rng := rand.New(rand.NewPCG(1, 9))
	normalization := []string{
		"m = ReduceMean(x, last)", "c = Sub(x, m)", "s = Pow(c, two)", "v = ReduceMean(s, last)", "p = Add(v, epsilon)",
		"r = Sqrt(p)", "q = Div(c, r)", "a = Mul(q, scale)", "y = Add(a, offset)",
	}
	gelu := []string{"d = Div(x, root)", "e = Erf(d)", "p = Add(e, one)", "a = Mul(x, p)", "y = Mul(a, half)"}
	change := func(lines []string, line int, to string) []string {
		lines = slices.Clone(lines)
		lines[line] = to
		return lines
	}
	const all = "ReduceMean Sub Pow ReduceMean Add Sqrt Div Mul Add"
	for _, c := range []struct {
		name  string
		lines []string
		want  string // operators
	}{
		{"normalization", normalization, "LayerNormalization"},
		{"product", change(normalization, 2, "s = Mul(c, c)"), "LayerNormalization"},
		{"other order", change(change(normalization, 4, "p = Add(epsilon, v)"), 8, "y = Add(offset, a)"), "LayerNormalization"},
		{"wrong power", change(normalization, 2, "s = Pow(c, one)"), all},
		{"wrong difference", change(normalization, 1, "c = Sub(m, x)"), all},
		{"wrong quotient", change(normalization, 6, "q = Div(r, c)"), all},
		{"wrong axis", change(normalization, 3, "v = ReduceMean(s, first)"), all},
		{"scale that is not constant", change(normalization, 7, "a = Mul(q, x)"), all},
		{"value with another use", change(normalization, 8, "y = Add(a, m)"), all},
		{"gelu", gelu, "Gelu"},
		{"gelu with product", change(gelu, 0, "d = Mul(inverse, x)"), "Gelu"},
		{"gelu, other order", change(change(gelu, 3, "a = Mul(x, half)"), 4, "y = Mul(a, p)"), "Gelu"},
		{"gelu, wrong root", change(gelu, 0, "d = Div(x, two)"), "Div Erf Add Mul Mul"},
		{"gelu, wrong half", change(gelu, 4, "y = Mul(a, two)"), "Div Erf Add Mul Mul"},
		{"gelu, wrong factor", change(gelu, 3, "a = Mul(scale, p)"), "Div Erf Add Mul Mul"},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := newFile("x:float:00").constant("scale", bytesOf(randomFloats(rng, size)), 1, size).
				constant("offset", bytesOf(randomFloats(rng, size)), 1, size).
				constant("last", slices.Repeat([]byte{0xff}, 8), 7, 1).constant("first", make([]byte, 8), 7, 1)
			for name, v := range map[string]float64{"one": 1, "two": 2, "half": 0.5, "epsilon": 1e-5, "root": math.Sqrt2, "inverse": 1 / math.Sqrt2} {
				f.constant(name, bytesOf([]float32{float32(v)}), 1)
			}
			var names []string
			for _, line := range c.lines {
				f.step(line)
				name, _, _ := strings.Cut(line, " ")
				names = append(names, name)
			}
			if got := operatorsOf(t, f.build("y")); got != c.want {
				t.Fatalf("operators %s, want %s", got, c.want)
			}
			// With every value as an output, nothing can be replaced.
			steps := f.build(names...)
			if got := operatorsOf(t, steps); strings.Count(got, " ") != len(c.lines)-1 {
				t.Fatalf("operators %s, want all", got)
			}

			x := map[string]Tensor{"x": Floats(randomFloats(rng, 50*size), 50, size)}
			got, err := mustLoad(t, f.build("y")).Run(t.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			want, err := mustLoad(t, steps).Run(t.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			if err := same(got["y"], want["y"], 1e-5); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestFold(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 10))
	w := randomFloats(rng, 20*30)
	f := newFile("x:float:00").constant("w", bytesOf(w), 1, 30, 20).constant("bad", bytesOf(w[:3]), 1, 3).
		step("t = Transpose(w)").step("y = MatMul(x, t)")
	m := mustLoad(t, f.build("y"))
	if len(m.steps) != 1 || m.constants[m.steps[0].inputs[1]].prepared == nil {
		t.Errorf("%d steps, want one with prepared weights", len(m.steps))
	}
	x := Floats(randomFloats(rng, 40*20), 40, 20)
	got, err := m.Run(t.Context(), map[string]Tensor{"x": x})
	if err != nil {
		t.Fatal(err)
	}
	turned := permute(&Tensor{shape: []int{30, 20}, floats: w}, []int{1, 0})
	if i := differs(got["y"].Floats(), slowMatMul(t, &x, turned), 1e-4); i >= 0 {
		t.Errorf("value %d is wrong", i)
	}

	// Constants can be outputs, and wrong steps fail when the model runs.
	m = mustLoad(t, f.build("t"))
	for range 2 {
		out, err := m.Run(t.Context(), map[string]Tensor{"x": x})
		if err != nil || !sameBits(out["t"].Floats(), turned.floats) {
			t.Errorf("constant output is wrong, error %v", err)
		}
	}
	if _, err := mustLoad(t, newFile().constant("w", bytesOf(w), 1, 600).step("y = Reshape(w, w)").build("y")).Run(t.Context(), nil); err == nil {
		t.Error("no error for a wrong step with constants")
	}
}

// TestReuse runs random models. If all values are outputs, no memory is reused,
// so the other results must be the same.
func TestReuse(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 11))
	const size = 20 // more than smallBuffer values together
	for range 300 {
		f := newFile("x:float:00", "z:float:00").constant("w", bytesOf(randomFloats(rng, size*size)), 1, size, size).
			constant("s", bytesOf(randomFloats(rng, size)), 1, size).constant("shape", []byte{size, 0, 0, 0, 0, 0, 0, 0, size, 0, 0, 0, 0, 0, 0, 0}, 7, 2)
		names := []string{"x", "z", "w"}
		pick := func() string { return names[max(rng.IntN(len(names)), rng.IntN(len(names)))] }
		for i := range 25 {
			name, a, b := fmt.Sprint("v", i), pick(), pick()
			if rng.IntN(6) == 0 {
				// Pieces that share their memory, of which one changes.
				f.step(name + "p, " + name + "q = Split(" + a + ")").step(name + "r = Tanh(" + name + "p)").
					step(name + " = Concat:axis=0(" + name + "q, " + name + "r)")
				names = append(names, name) // the pieces have another shape
				continue
			}
			f.step(name + " = " + []string{
				"Add(" + a + ", " + b + ")", "Sub(" + a + ", " + b + ")", "Mul(" + a + ", s)", "Sub(s, " + a + ")",
				"Softmax(" + a + ")", "Tanh(" + a + ")", "Gelu(" + a + ")", "Transpose(" + a + ")", "Reshape(" + a + ", shape)",
				"Identity(" + a + ")", "LayerNormalization(" + a + ", s, s)", "LayerNormalization(" + a + ", " + b + ")",
				"MatMul(" + a + ", " + b + ")",
			}[rng.IntN(13)])
			names = append(names, name)
		}
		last := names[len(names)-2:]
		x := map[string]Tensor{"x": Floats(randomFloats(rng, size*size), size, size), "z": Floats(randomFloats(rng, size*size), size, size)}
		before := cloneTensors(x)
		want, err := mustLoad(t, f.build(names[3:]...)).run(t.Context(), x)
		if err != nil {
			t.Fatal(err)
		}
		m := mustLoad(t, f.build(last...))
		var results [3]map[string]Tensor
		var wait sync.WaitGroup
		for i := range results {
			wait.Go(func() {
				var err error
				if results[i], err = m.run(t.Context(), x); err != nil {
					t.Error(err)
				}
			})
		}
		wait.Wait()
		for _, got := range results {
			for _, name := range last {
				if !slices.EqualFunc(got[name].Floats(), want[name].Floats(), func(a, b float32) bool { return a == b || a != a && b != b }) {
					t.Fatalf("%s is wrong", name)
				}
			}
		}
		for name := range x {
			if !sameBits(x[name].Floats(), before[name].Floats()) {
				t.Fatalf("input %s was changed", name)
			}
		}
	}
}
