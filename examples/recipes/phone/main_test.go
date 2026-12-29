package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"recipes/corpus"
	"recipes/internal/madeup"
)

func TestTrainAndSteps(t *testing.T) {
	folder := t.TempDir()
	madeup.Write(t, folder)
	recipes, err := corpus.Read(folder)
	if err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(folder, "tiny.model")
	if err := train(t.Context(), io.Discard, recipes[:20], recipes[20:25], 1, name); err != nil {
		t.Fatal(err)
	}
	text := "Fry the eggs in a pan for 7 minutes."
	var out bytes.Buffer
	if err := run(t.Context(), []string{"steps", "-model", name}, strings.NewReader(text), &out); err != nil || out.String() != "1. "+text+"\n" {
		t.Errorf("got %q, %v", &out, err)
	}
	out.Reset()
	if err := run(t.Context(), []string{"steps", "-json", "-model", name}, strings.NewReader(text), &out); err != nil || !strings.Contains(out.String(), `"7 minutes"`) {
		t.Errorf("got %q, %v", &out, err)
	}
}

func TestCommands(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	for _, args := range [][]string{nil, {"cook"}, {"steps", "a", "b"}, {"steps"}, {"steps", "-model", missing}} {
		if err := run(t.Context(), args, strings.NewReader(""), io.Discard); err == nil {
			t.Errorf("%q: got no error", args)
		}
	}
	if err := os.WriteFile(missing, []byte("damaged"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run(t.Context(), []string{"steps", "-model", missing}, strings.NewReader("Bake."), io.Discard); err == nil {
		t.Error("damaged model: got no error")
	}
}
