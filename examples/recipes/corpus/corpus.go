// Package corpus reads the English Recipe Flow Graph Corpus.
package corpus

import (
	"archive/zip"
	"bufio"
	"errors"
	"fmt"
	"io"
	"path"
	"path/filepath"
	"strings"

	"recipes/cooking"
)

// Read reads the recipes of the corpus, which Download has put in folder. It does
// not use the links between words yet, which are in other files.
func Read(folder string) ([]cooking.Recipe, error) {
	var recipes []cooking.Recipe
	for _, name := range []string{"r-100.zip", "r-200.zip"} {
		archive, err := zip.OpenReader(filepath.Join(folder, name))
		if err != nil {
			return nil, err
		}
		for _, f := range archive.File {
			if path.Ext(f.Name) != ".list" {
				continue
			}
			var r cooking.Recipe
			content, err := f.Open()
			if err == nil {
				r, err = readList(content)
				err = errors.Join(err, content.Close())
			}
			if err != nil {
				archive.Close()
				return nil, fmt.Errorf("%s: %s: %w", name, f.Name, err)
			}
			r.Name = strings.TrimSuffix(path.Base(f.Name), ".list")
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
func readList(content io.Reader) (cooking.Recipe, error) {
	var r cooking.Recipe
	last := ""
	lines := bufio.NewScanner(content)
	for lines.Scan() {
		fields := strings.Fields(lines.Text())
		if len(fields) != 6 {
			continue // two lines of the corpus have no word or no label
		}
		label := fields[5]
		if _, ok := cooking.LabelNumbers[label]; !ok {
			return cooking.Recipe{}, fmt.Errorf("unknown label %q", label)
		}
		if sentence := fields[0] + " " + fields[1]; sentence != last {
			r.Sentences = append(r.Sentences, nil)
			last = sentence
		}
		s := &r.Sentences[len(r.Sentences)-1]
		*s = append(*s, cooking.Word{Text: fields[3], Label: label})
	}
	if err := lines.Err(); err != nil {
		return cooking.Recipe{}, err
	}
	if len(r.Sentences) == 0 {
		return cooking.Recipe{}, errors.New("no words")
	}
	return r, nil
}
