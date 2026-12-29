package tiny

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/lnashier/gonet"
	"recipes/cooking"
	"recipes/corpus"
	"recipes/internal/madeup"
)

// trained returns a model for the made-up corpus, and recipes to test it with.
func trained(t *testing.T) (*Model, []cooking.Recipe) {
	folder := t.TempDir()
	madeup.Write(t, folder)
	recipes, err := corpus.Read(folder)
	if err != nil {
		t.Fatal(err)
	}
	m, _, err := Train(t.Context(), recipes[:30], recipes[30:40], 1)
	if err != nil {
		t.Fatal(err)
	}
	return m, recipes[40:]
}

func TestModel(t *testing.T) {
	m, recipes := trained(t)
	if size := len(m.File()); size > 100_000 {
		t.Errorf("the file has %d bytes, want at most 100,000", size)
	}
	var out bytes.Buffer
	if err := cooking.Test(t.Context(), &out, m.Label, recipes); err != nil || !strings.Contains(out.String(), "100.0% of 2000 words") {
		t.Errorf("the network did not learn a simple corpus (err %v):\n%s", err, &out)
	}

	again, err := Open(m.File())
	if err != nil {
		t.Fatal(err)
	}
	var others sync.WaitGroup
	for _, model := range []*Model{m, again, again} {
		others.Go(func() {
			text, err := model.Steps("Chop the onions in a bowl for 5 minutes. Fry the eggs in a pan for 7 minutes.")
			var steps []cooking.Step
			if err := errors.Join(err, json.Unmarshal([]byte(text), &steps)); err != nil {
				t.Error(err)
			}
			if len(steps) != 2 || steps[1].Text != "Fry the eggs in a pan for 7 minutes." || !slices.Equal(steps[1].Times, []string{"7 minutes"}) {
				t.Errorf("got %+v", steps)
			}
		})
	}
	others.Wait()
	if _, err := m.Steps(" \n"); err == nil {
		t.Error("empty recipe: got no error")
	}

	var file small
	z, err := gzip.NewReader(bytes.NewReader(m.File()))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.NewDecoder(z).Decode(&file); err != nil {
		t.Fatal(err)
	}
	if len(file.Layers) != 2 || len(file.Layers[0].Weights) != inputs*16 {
		t.Fatalf("got %d layers", len(file.Layers))
	}

	content, err := json.Marshal(file)
	if err != nil {
		t.Fatal(err)
	}
	pack := func(content []byte) []byte {
		var b bytes.Buffer
		z := gzip.NewWriter(&b)
		if _, err := z.Write(content); err != nil {
			t.Fatal(err)
		}
		if err := z.Close(); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	change := func(f func(s *small)) []byte {
		s := small{file.Inputs, slices.Clone(file.Layers)}
		f(&s)
		data, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		return pack(data)
	}
	for name, file := range map[string][]byte{
		"empty":            nil,
		"not compressed":   content,
		"cut":              m.File()[:len(m.File())/2],
		"not JSON":         pack([]byte("hello")),
		"no layers":        change(func(s *small) { s.Layers = nil }),
		"other inputs":     change(func(s *small) { s.Inputs++ }),
		"other outputs":    change(func(s *small) { s.Layers = s.Layers[:1] }),
		"missing weights":  change(func(s *small) { s.Layers[0].Weights = s.Layers[0].Weights[1:] }),
		"missing scales":   change(func(s *small) { s.Layers[1].Scales = nil }),
		"other activation": change(func(s *small) { s.Layers[0].Activation = "x" }),
	} {
		if m, err := Open(file); !errors.Is(err, gonet.ErrModel) || m != nil {
			t.Errorf("%s: got %v, want ErrModel", name, err)
		}
	}
}

// The errors of rounding must stay below half of what one step stands for.
func TestShrink(t *testing.T) {
	nn, err := gonet.New(gonet.Config{Inputs: inputs, Layers: []gonet.Layer{{Size: outputs, Activation: gonet.Linear}}, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	file, err := shrink(nn)
	if err != nil {
		t.Fatal(err)
	}
	rounded, err := expand(file)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 0))
	for range 100 {
		input := make([]float64, inputs)
		input[rng.IntN(inputs)] = 1 // the output is one weight of each node
		want, err := nn.Predict(input)
		if err != nil {
			t.Fatal(err)
		}
		got, err := rounded.Predict(input)
		if err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if d := got[i] - want[i]; d > 0.001 || d < -0.001 {
				t.Fatalf("a weight became %v instead of %v", got[i], want[i])
			}
		}
	}
}

func TestCanFollow(t *testing.T) {
	for _, tt := range []struct {
		before, label string
		want          bool
	}{
		{"O", "O", true}, {"O", "F-B", true}, {"O", "F-I", false}, {"F-B", "F-I", true}, {"F-I", "F-I", true}, {"T-I", "F-I", false},
		{"Ac-B", "Ac2-I", false}, {"Ac2-B", "Ac-I", false}, {"Ac2-B", "Ac2-I", true},
	} {
		if got := canFollow(cooking.LabelNumbers[tt.before], cooking.LabelNumbers[tt.label]); got != tt.want {
			t.Errorf("%s after %s: got %v", tt.label, tt.before, got)
		}
	}
}
