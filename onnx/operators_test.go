package onnx

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"slices"
	"strings"
	"testing"

	"github.com/lnashier/gonet/internal/onnxfile"
)

// readCases returns the files of each test case of the ONNX project.
func readCases(t testing.TB) map[string]map[string][]byte {
	t.Helper()
	f, err := os.Open("testdata/operators.tar.gz")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	unpacked, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]map[string][]byte{}
	for r := tar.NewReader(unpacked); ; {
		header, err := r.Next()
		if err == io.EOF {
			return cases
		}
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(r)
		if err != nil {
			t.Fatal(err)
		}
		name, file := path.Split(header.Name)
		if cases[name] == nil {
			cases[name] = map[string][]byte{}
		}
		cases[name][file] = data
	}
}

// TestOperators runs the test cases of the ONNX project; see testdata/README.md.
func TestOperators(t *testing.T) {
	cases := readCases(t)

	tested := map[string]bool{}
	for name, files := range cases {
		t.Run(path.Clean(name), func(t *testing.T) {
			file, err := onnxfile.Parse(files["model.onnx"])
			if err != nil {
				t.Fatal(err)
			}
			for _, n := range file.Nodes {
				tested[n.Operator] = true
			}
			m, err := Load(bytes.NewReader(files["model.onnx"]))
			if err != nil {
				t.Fatal(err)
			}
			inputs := map[string]Tensor{}
			for i, in := range m.inputs {
				inputs[in.Name] = readTensor(t, files[fmt.Sprintf("input_%d.pb", i)])
			}
			before := cloneTensors(inputs)
			outputs, err := m.run(t.Context(), inputs)
			if err != nil {
				t.Fatal(err)
			}
			for i, out := range m.outputs {
				tolerance := 1e-5
				if path.Clean(name) == "averagepool_2d_ceil_last_window_starts_on_pad" {
					tolerance = 1e-4 // its results are rounded to four digits
				}
				if err := same(outputs[out.Name], readTensor(t, files[fmt.Sprintf("output_%d.pb", i)]), tolerance); err != nil {
					t.Errorf("output %s: %v", out.Name, err)
				}
			}
			for name, in := range inputs {
				if err := same(in, before[name], 0); err != nil {
					t.Errorf("input %s was changed: %v", name, err)
				}
			}
		})
	}
	for name := range operators {
		// The case for Mish is too large, and the others are not operators of ONNX.
		if !tested[name] && name != "Mish" && !strings.HasPrefix(name, "gonet.") {
			t.Errorf("no test for operator %s", name)
		}
	}
}

// TestSlice has the cases for Slice that are too large in ONNX's own tests.
func TestSlice(t *testing.T) {
	m := mustLoad(t, newFile("x:float:000", "starts:int", "ends:int", "axes:int", "steps:int").
		step("all = Slice(x, starts, ends, axes, steps)").step("three = Slice(x, starts, ends, axes)").step("two = Slice(x, starts, ends)").
		build("all", "three", "two"))
	x := make([]float32, 24) // shape 2, 3, 4, so that value i, j, k is 12i + 4j + k
	for i := range x {
		x[i] = float32(i)
	}
	run := func(starts, ends, axes, steps []int64) map[string]Tensor {
		t.Helper()
		out, err := m.Run(t.Context(), map[string]Tensor{"x": Floats(x, 2, 3, 4), "starts": Ints(starts), "ends": Ints(ends), "axes": Ints(axes), "steps": Ints(steps)})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	check := func(name string, got Tensor, shape []int, want ...float32) {
		t.Helper()
		if err := same(got, Floats(want, shape...), 0); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}

	out := run([]int64{0, 1}, []int64{1, 1000}, []int64{0, 1}, []int64{1, 1})
	for _, name := range []string{"all", "three", "two"} {
		check(name, out[name], []int{1, 2, 4}, 4, 5, 6, 7, 8, 9, 10, 11)
	}
	check("negative axes", run([]int64{-2, -1000}, []int64{-1, 1}, []int64{-1, -2}, []int64{1, 1})["three"], []int{2, 1, 1}, 2, 14)
	check("backwards", run([]int64{-1, 1}, []int64{-1000, 2}, []int64{2, 0}, []int64{-2, 1})["all"], []int{1, 3, 2}, 15, 13, 19, 17, 23, 21)
	check("nothing", run([]int64{2}, []int64{1}, []int64{1}, []int64{1})["all"], []int{2, 0, 4})
}

func readTensor(t *testing.T, data []byte) Tensor {
	t.Helper()
	file, err := onnxfile.ParseTensor(data)
	if err != nil {
		t.Fatal(err)
	}
	tensor, err := fromFile(file)
	if err != nil {
		t.Fatal(err)
	}
	return *tensor.widened()
}

func cloneTensors(tensors map[string]Tensor) map[string]Tensor {
	c := map[string]Tensor{}
	for name, t := range tensors {
		t.floats, t.ints = slices.Clone(t.floats), slices.Clone(t.ints)
		c[name] = t
	}
	return c
}

// same returns an error if two tensors differ by more than tolerance, relative
// for numbers above 1.
func same(got, want Tensor, tolerance float64) error {
	if !slices.Equal(got.shape, want.shape) || got.kind != want.kind {
		return fmt.Errorf("got %s of shape %v, want %s of shape %v", got.kind, got.shape, want.kind, want.shape)
	}
	if err := got.check(); err != nil {
		return err
	}
	if !slices.Equal(got.ints, want.ints) {
		return fmt.Errorf("got %v, want %v", got.ints, want.ints)
	}
	for i, w := range want.floats {
		g, w := float64(got.floats[i]), float64(w)
		if g != w && !(math.Abs(g-w) <= tolerance*max(1, math.Abs(w))) && !(math.IsNaN(g) && math.IsNaN(w)) {
			return fmt.Errorf("value %d is %v, want %v", i, g, w)
		}
	}
	return nil
}
