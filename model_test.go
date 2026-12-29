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

// TestLoadVersion2 reads a file that must stay readable. Do not change it.
func TestLoadVersion2(t *testing.T) {
	nn, err := LoadFile("testdata/model-v2.json")
	if err != nil {
		t.Fatal(err)
	}
	// Scaling turns the input into 1 and -1, the input used for version 1. The
	// outputs 7, -3 and 7 are then scaled back.
	if got, want := mustPredict(t, nn, 12, 200), []float64{7, 497000, 4.5}; !near(got, want) {
		t.Errorf("Predict = %v, want %v", got, want)
	}
}

// TestLoadVersion4 reads a file that must stay readable. Do not change it.
func TestLoadVersion4(t *testing.T) {
	nn, err := LoadFile("testdata/model-v4.json")
	if err != nil {
		t.Fatal(err)
	}
	a := -0.15865525393145707         // GELU of -1
	b := 3 * a / (1 + math.Exp(-3*a)) // SiLU
	c := math.Exp(4*b) - 1            // ELU
	d := 0.01 * (5*c + 0.5)           // LeakyReLU
	if got := mustPredict(t, nn, -1); !near(got, []float64{d}) {
		t.Errorf("Predict = %v, want %v", got, d)
	}
	var buf bytes.Buffer
	if err := nn.Save(&buf); err != nil || !strings.Contains(buf.String(), `"version":4,`) {
		t.Errorf("saved as %s, %v", buf.String(), err)
	}
}

func TestSaveUsesOldestVersion(t *testing.T) {
	scaling := Scaling{Offsets: []float64{1}, Scales: []float64{2}}
	for _, tt := range []struct {
		scaling, targetScaling Scaling
		want                   string
	}{
		{Scaling{}, Scaling{}, `"version":1,`},
		{scaling, Scaling{}, `"version":2,`},
		{Scaling{}, scaling, `"version":2,`},
		{scaling, scaling, `"version":2,`},
	} {
		nn := mustNew(t, Config{
			Inputs: 1, Layers: []Layer{{1, Linear}}, Scaling: tt.scaling, TargetScaling: tt.targetScaling,
		})
		var buf bytes.Buffer
		if err := nn.Save(&buf); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(buf.String(), tt.want) {
			t.Errorf("file is %s, want %s", buf.String(), tt.want)
		}
		if got, err := Load(&buf); err != nil || !reflect.DeepEqual(got, nn) {
			t.Errorf("loaded network differs from the saved one (err %v)", err)
		}
	}
}

func TestLoadRejectsInvalidScaling(t *testing.T) {
	const layers = `"layers":[{"size":1,"activation":"linear","weights":[1,2],"biases":[3]}]}`
	file := func(version, scaling string) string {
		return `{"format":"gonet","version":` + version + `,"inputs":2,` + scaling + layers
	}
	const scaling = `"scaling":{"offsets":[1,2],"scales":[3,4]},`
	if _, err := Load(strings.NewReader(file("2", scaling))); err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string]string{
		"version 1 with scaling":    file("1", scaling),
		"version 2 without scaling": file("2", ""),
		"empty object":              file("2", `"scaling":{},`),
		"empty lists":               file("2", `"scaling":{"offsets":[],"scales":[]},`),
		"missing scale":             file("2", `"scaling":{"offsets":[1,2],"scales":[3]},`),
		"zero scale":                file("2", `"scaling":{"offsets":[1,2],"scales":[3,0]},`),
		"null offset":               file("2", `"scaling":{"offsets":[1,null],"scales":[3,4]},`),
		"version 1 with target":     file("1", `"target_scaling":{"offsets":[1],"scales":[2]},`),
		"empty target":              file("2", `"target_scaling":{"offsets":[],"scales":[]},`),
		"target too long":           file("2", `"target_scaling":{"offsets":[1,2],"scales":[3,4]},`),
		"unknown field":             file("2", `"scaling":{"offsets":[1,2],"scales":[3,4],"extra":1},`),
	} {
		if nn, err := Load(strings.NewReader(content)); !errors.Is(err, ErrModel) || nn != nil {
			t.Errorf("%s: Load = %v, %v, want ErrModel", name, nn, err)
		}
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
		{"newer version", `"version":1,`, `"version":5,"extra":{},`, "version 5 is newer"},
		{"unknown field", `"inputs"`, `"extra":{},"inputs"`, "extra"},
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
	before, err := os.Stat(name) // Windows only knows whether a file can be written
	if err != nil {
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
	if info, err := os.Stat(name); err != nil {
		t.Error(err)
	} else if info.Mode() != before.Mode() {
		t.Errorf("permissions = %v, want %v", info.Mode(), before.Mode())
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
	for _, name := range []string{"testdata/model-v1.json", "testdata/model-v2.json", "testdata/model-v3.json", "testdata/model-v4.json"} {
		model, err := os.ReadFile(name)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(model)
	}
	f.Add([]byte(`{"format":"gonet","version":1,"inputs":1,"layers":[{"size":1,"activation":"softmax","weights":[1],"biases":[0]}]}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		nn, err := Load(bytes.NewReader(data))
		if err != nil {
			if !errors.Is(err, ErrModel) {
				t.Fatalf("err = %v, want ErrModel", err)
			}
			return
		}
		// A tiny scale can make even 0 too large, which must be an error.
		if _, err := nn.Predict(make([]float64, nn.inputs)); err != nil && !errors.Is(err, ErrValue) {
			t.Fatal(err)
		}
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
