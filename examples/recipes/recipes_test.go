package main

import (
	"bytes"
	"context"
	"hash/fnv"
	"io"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"recipes/cooking"
	"recipes/corpus"
	"recipes/internal/madeup"
)

// fakeVectors gives every word a vector that depends on its spelling only.
func fakeVectors(_ context.Context, sentences [][]cooking.Word) error {
	for _, s := range sentences {
		for i := range s {
			h := fnv.New64()
			h.Write([]byte(strings.ToLower(s[i].Text)))
			rng := rand.New(rand.NewPCG(h.Sum64(), 0))
			s[i].Vector = []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		}
	}
	return nil
}

func TestTrain(t *testing.T) {
	folder := t.TempDir()
	madeup.Write(t, folder)
	recipes, err := corpus.Read(folder)
	if err != nil {
		t.Fatal(err)
	}
	if err := addVectors(t.Context(), recipes, fakeVectors); err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(folder, "labels.json")
	var out bytes.Buffer
	if err := train(t.Context(), &out, recipes[:60], recipes[60:70], 1, name); err != nil {
		t.Fatal(err)
	}
	l, err := loadLabeler(name, fakeVectors)
	if err != nil {
		t.Fatal(err)
	}
	if err := cooking.Test(t.Context(), &out, l.label, recipes[70:]); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "100.0% of 500 words") {
		t.Errorf("the network did not learn a simple corpus:\n%s", &out)
	}

	steps, err := cooking.Steps(t.Context(), l.label, "Chop the onions in a bowl for 5 minutes. Fry the eggs in a pan for 7 minutes.")
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) != 2 || steps[1].Number != 2 || steps[1].Text != "Fry the eggs in a pan for 7 minutes." || !slices.Equal(steps[1].Times, []string{"7 minutes"}) {
		t.Errorf("got %+v", steps)
	}
}

func TestCommands(t *testing.T) {
	for _, tt := range []struct {
		in   string
		args []string
	}{
		{args: nil}, {args: []string{"cook"}}, {args: []string{"steps", "a", "b"}}, {args: []string{"steps"}}, {" \n", []string{"steps"}},
		{strings.Repeat("a", 1<<20+1), []string{"steps"}}, {args: []string{"steps", filepath.Join(t.TempDir(), "missing")}},
	} {
		if err := run(t.Context(), tt.args, strings.NewReader(tt.in), io.Discard); err == nil {
			t.Errorf("%q: got no error", tt.args)
		}
	}
}
