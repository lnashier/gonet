package main

import (
	"archive/zip"
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"path"
	"path/filepath"
	"strings"
)

// recipe is a recipe from the corpus: sentences of labeled words.
type recipe struct {
	name      string
	sentences [][]word
}

// word is one word, number or punctuation mark.
type word struct {
	text   string
	label  string // from the corpus, or empty
	vector []float64

	from, to int // where it is in the text, if it does not come from the corpus
}

// readCorpus reads the recipes of the English Recipe Flow Graph Corpus. It does
// not use the links between words yet, which are in other files.
func readCorpus(folder string) ([]recipe, error) {
	var recipes []recipe
	for _, name := range []string{"r-100.zip", "r-200.zip"} {
		archive, err := zip.OpenReader(filepath.Join(folder, name))
		if err != nil {
			return nil, err
		}
		for _, f := range archive.File {
			if path.Ext(f.Name) != ".list" {
				continue
			}
			var r recipe
			content, err := f.Open()
			if err == nil {
				r, err = readList(content)
				err = errors.Join(err, content.Close())
			}
			if err != nil {
				archive.Close()
				return nil, fmt.Errorf("%s: %s: %w", name, f.Name, err)
			}
			r.name = strings.TrimSuffix(path.Base(f.Name), ".list")
			recipes = append(recipes, r)
		}
		if err := archive.Close(); err != nil {
			return nil, err
		}
	}
	return recipes, nil
}

// readList reads a file of the corpus. A line has the numbers of the step, the
// sentence and the character, then the word, its part of speech and its label.
func readList(content io.Reader) (recipe, error) {
	var r recipe
	last := ""
	lines := bufio.NewScanner(content)
	for lines.Scan() {
		fields := strings.Fields(lines.Text())
		if len(fields) != 6 {
			continue // two lines of the corpus have no word or no label
		}
		label := fields[5]
		if _, ok := labelNumbers[label]; !ok {
			return recipe{}, fmt.Errorf("unknown label %q", label)
		}
		if sentence := fields[0] + " " + fields[1]; sentence != last {
			r.sentences = append(r.sentences, nil)
			last = sentence
		}
		s := &r.sentences[len(r.sentences)-1]
		*s = append(*s, word{text: fields[3], label: label})
	}
	if err := lines.Err(); err != nil {
		return recipe{}, err
	}
	if len(r.sentences) == 0 {
		return recipe{}, errors.New("no words")
	}
	return r, nil
}

func addVectors(ctx context.Context, recipes []recipe, vectors vectorizer) error {
	for _, r := range recipes {
		if err := vectors(ctx, r.sentences); err != nil {
			return fmt.Errorf("%s: %w", r.name, err)
		}
	}
	return nil
}
