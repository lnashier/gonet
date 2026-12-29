// Package madeup writes made-up recipes for tests, so that these need no
// download.
package madeup

import (
	"archive/zip"
	"bytes"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

// Write writes a corpus of 80 simple recipes with 5 sentences each.
func Write(t testing.TB, folder string) {
	verbs, foods, tools := []string{"Chop", "Fry", "Boil", "Mix"}, []string{"onions", "eggs", "rice", "carrots"}, []string{"pan", "bowl", "pot"}
	rng := rand.New(rand.NewPCG(1, 0))
	for _, name := range []string{"r-100.zip", "r-200.zip"} {
		var file bytes.Buffer
		archive := zip.NewWriter(&file)
		for i := range 40 {
			w, err := archive.Create(fmt.Sprintf("x/recipe-%d.list", i))
			if err != nil {
				t.Fatal(err)
			}
			for step := range 5 {
				for j, line := range []string{
					verbs[rng.IntN(4)] + " VV0 Ac-B", "the AT O", foods[rng.IntN(4)] + " NN1 F-B", "in II O", "a AT O", tools[rng.IntN(3)] + " NN1 T-B",
					"for IF O", fmt.Sprint(rng.IntN(60), " MC D-B"), "minutes NN D-I", ". . O",
				} {
					fmt.Fprintf(w, "%d 1 %d %s\n", step+1, j, line)
				}
			}
			fmt.Fprintln(w, "6 1 1 word") // incomplete, as two lines of the corpus
		}
		if _, err := archive.Create("x/recipe-0.flow"); err != nil {
			t.Fatal(err)
		}
		if err := archive.Close(); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(folder, name), file.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
