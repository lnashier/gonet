package gonet

import (
	"bytes"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"testing/iotest"
)

func TestSaveLoad(t *testing.T) {
	for _, output := range activations {
		nn := mustNew(t, Config{Inputs: 3, Layers: []Layer{{4, ReLU}, {5, Tanh}, {2, output}}, Seed: 1})
		// Values that are easy to lose when rounding.
		nn.layers[0].biases = []float64{0.1, math.MaxFloat64, math.SmallestNonzeroFloat64, -1.0 / 3}
		var buf bytes.Buffer
		if err := nn.Save(&buf); err != nil {
			t.Fatal(err)
		}
		got, err := Load(&buf)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, nn) {
			t.Errorf("%s: loaded network differs from the saved one", output)
		}
	}
}

// TestLoadVersion1 reads a file that must stay readable. Do not change it.
func TestLoadVersion1(t *testing.T) {
	nn, err := LoadFile("testdata/model-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	// The same network as in TestPredict.
	if got, want := mustPredict(t, nn, 1, -1), []float64{7, -3, 7}; !near(got, want) {
		t.Errorf("Predict = %v, want %v", got, want)
	}
}

func TestLoadRejectsInvalidModel(t *testing.T) {
	const ok = `{"format":"gonet","version":1,"inputs":2,"layers":[{"size":1,"activation":"linear","weights":[1,2],"biases":[3]}]}`
	if _, err := Load(strings.NewReader(ok)); err != nil {
		t.Fatal(err)
	}
	tests := []struct{ name, old, new, message string }{
		{"empty", ok, "", ""},
		{"not JSON", ok, "model", ""},
		{"null", ok, "null", "format"},
		{"cut short", `[3]}]}`, `[3`, ""},
		{"two models", ok, ok + ok, ""},
		{"other format", `"gonet"`, `"other"`, `format is "other"`},
		{"no version", `"version":1,`, ``, "unknown version 0"},
		{"newer version", `"version":1,`, `"version":2,"scaling":{},`, "version 2 is newer"},
		{"unknown field", `"inputs"`, `"scaling":{},"inputs"`, "scaling"},
		{"no inputs", `"inputs":2,`, ``, "Inputs"},
		{"no layers", `"layers":[`, `"layers":[],"x":[`, ""},
		{"unknown activation", `linear`, `cubic`, "cubic"},
		{"missing weight", `[1,2]`, `[1]`, "got 1 weights, want 2"},
		{"extra weight", `[1,2]`, `[1,2,3]`, "got 3 weights, want 2"},
		{"no weights", `"weights":[1,2],`, ``, "got 0 weights"},
		{"missing bias", `[3]`, `[]`, "got 0 biases, want 1"},
		{"null weight", `[1,2]`, `[1,null]`, "null"},
		{"text weight", `[1,2]`, `[1,"2"]`, ""},
		{"weight too large", `[1,2]`, `[1,2e999]`, ""},
		{"huge size", `"size":1`, `"size":9223372036854775807`, "more than"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			nn, err := Load(strings.NewReader(strings.Replace(ok, tt.old, tt.new, 1)))
			if !errors.Is(err, ErrModel) || nn != nil {
				t.Fatalf("Load = %v, %v, want ErrModel", nn, err)
			}
			if !strings.Contains(err.Error(), tt.message) {
				t.Errorf("err = %q, want it to mention %q", err, tt.message)
			}
		})
	}
}

func TestLoadReportsReadError(t *testing.T) {
	broken := errors.New("broken")
	if _, err := Load(iotest.ErrReader(broken)); !errors.Is(err, broken) || errors.Is(err, ErrModel) {
		t.Errorf("err = %v, want the reader's error and not ErrModel", err)
	}
}

func TestSaveFile(t *testing.T) {
	dir := t.TempDir()
	name := filepath.Join(dir, "new", "folder", "model.json")
	first := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Linear}}, Seed: 1})
	second := mustNew(t, Config{Inputs: 2, Layers: []Layer{{1, Linear}}, Seed: 2})
	check := func(want *Network) {
		t.Helper()
		got, err := LoadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Error("loaded network differs from the saved one")
		}
		files, err := os.ReadDir(filepath.Dir(name))
		if err != nil || len(files) != 1 {
			t.Errorf("folder holds %v (err %v), want only the model", files, err)
		}
	}

	if err := first.SaveFile(name); err != nil {
		t.Fatal(err)
	}
	check(first)

	// Replacing through a link keeps the link and the file's permissions.
	if err := os.Chmod(name, 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "current.json")
	if err := os.Symlink(name, link); err != nil {
		t.Skip("no symbolic links:", err)
	}
	if err := second.SaveFile(link); err != nil {
		t.Fatal(err)
	}
	check(second)
	if info, err := os.Lstat(link); err != nil || info.Mode()&fs.ModeSymlink == 0 {
		t.Errorf("the link was replaced (err %v)", err)
	}
	if info, err := os.Stat(name); err != nil || info.Mode().Perm() != 0o600 {
		t.Errorf("permissions = %v (err %v), want 0600", info.Mode().Perm(), err)
	}

	// A failed save leaves the old file alone. NaN cannot be written as JSON.
	bad := first.Clone()
	bad.layers[0].weights[0] = math.NaN()
	if err := bad.SaveFile(name); err == nil {
		t.Error("saving NaN succeeded, want an error")
	}
	check(second)
}

func TestFileErrors(t *testing.T) {
	dir := t.TempDir()
	if _, err := LoadFile(filepath.Join(dir, "missing.json")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing file: err = %v, want fs.ErrNotExist", err)
	}
	name := filepath.Join(dir, "text")
	if err := os.WriteFile(name, []byte("text"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFile(name); !errors.Is(err, ErrModel) || !strings.Contains(err.Error(), name) {
		t.Errorf("not a model: err = %v, want ErrModel and the file name", err)
	}
	nn := mustNew(t, Config{Inputs: 1, Layers: []Layer{{1, Linear}}})
	if err := nn.SaveFile(filepath.Join(name, "model.json")); err == nil {
		t.Error("saving below a file succeeded, want an error")
	}
	if err := nn.SaveFile(dir); err == nil {
		t.Error("saving over a folder succeeded, want an error")
	}
}

// FuzzLoad checks that Load never panics, and that whatever it accepts can be
// used and saved.
func FuzzLoad(f *testing.F) {
	model, err := os.ReadFile("testdata/model-v1.json")
	if err != nil {
		f.Fatal(err)
	}
	f.Add(model)
	f.Add([]byte(`{"format":"gonet","version":1,"inputs":1,"layers":[{"size":1,"activation":"softmax","weights":[1],"biases":[0]}]}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		nn, err := Load(bytes.NewReader(data))
		if err != nil {
			if !errors.Is(err, ErrModel) {
				t.Fatalf("err = %v, want ErrModel", err)
			}
			return
		}
		mustPredict(t, nn, make([]float64, nn.inputs)...)
		var buf bytes.Buffer
		if err := nn.Save(&buf); err != nil {
			t.Fatal(err)
		}
		again, err := Load(&buf)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(again, nn) {
			t.Error("network changed after saving and loading")
		}
	})
}
