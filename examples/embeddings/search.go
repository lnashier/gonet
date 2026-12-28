package main

import (
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/lnashier/gonet/onnx"
)

// maxParts is how many word parts all-MiniLM-L6-v2 was trained to read.
const maxParts = 256

// encoder turns texts into lists of numbers, called vectors. Texts with a
// similar meaning have similar vectors.
type encoder struct {
	words *wordPiece
	model *onnx.Model
}

func loadEncoder(folder string) (*encoder, error) {
	words, err := loadWordPiece(filepath.Join(folder, "vocab.txt"))
	if err != nil {
		return nil, err
	}
	model, err := onnx.LoadFile(filepath.Join(folder, "model.onnx"))
	if err != nil {
		return nil, err
	}
	return &encoder{words, model}, nil
}

// encode returns the vector of a text, with a length of 1.
func (e *encoder) encode(text string) ([]float32, error) {
	ids := e.words.split(text, maxParts)
	mask := make([]int64, len(ids)) // 1 for each part to read; 0 is for filling up a batch
	for i := range mask {
		mask[i] = 1
	}
	outputs, err := e.model.Run(map[string]onnx.Tensor{
		"input_ids":      onnx.Ints(ids, 1, len(ids)),
		"attention_mask": onnx.Ints(mask, 1, len(ids)),
		"token_type_ids": onnx.Ints(make([]int64, len(ids)), 1, len(ids)),
	})
	if err != nil {
		return nil, err
	}

	// The model returns a vector for each part. Their average stands for the text.
	states := outputs["last_hidden_state"].Floats()
	vector := make([]float32, len(states)/len(ids))
	for i, v := range states {
		vector[i%len(vector)] += v
	}
	length := math.Sqrt(float64(similarity(vector, vector)))
	for i := range vector {
		vector[i] /= float32(length)
	}
	return vector, nil
}

// similarity returns 1 for the same meaning, and about 0 for unrelated texts.
func similarity(a, b []float32) float32 {
	sum := float32(0)
	for i, v := range a {
		sum += v * b[i]
	}
	return sum
}

type match struct {
	text  string
	score float32
}

// search returns the texts from the closest to the question on.
func (e *encoder) search(question string, texts []string) ([]match, error) {
	q, err := e.encode(question)
	if err != nil {
		return nil, err
	}
	matches := make([]match, len(texts))
	for i, text := range texts {
		v, err := e.encode(text) // a service would do this once and keep the vectors
		if err != nil {
			return nil, err
		}
		matches[i] = match{text, similarity(q, v)}
	}
	slices.SortStableFunc(matches, func(a, b match) int {
		switch {
		case a.score > b.score:
			return -1
		case a.score < b.score:
			return 1
		}
		return 0
	})
	return matches, nil
}

func runSearch(args []string) error {
	flags := flag.NewFlagSet("search", flag.ContinueOnError)
	file := flags.String("texts", "texts.txt", "a file with one text on each line")
	folder := flags.String("model", "bin/minilm", "the folder of the model")
	count := flags.Int("n", 3, "how many texts to show")
	if err := flags.Parse(args); err != nil {
		return err
	}
	question := strings.Join(flags.Args(), " ")
	if question == "" {
		return errors.New(`what to search for? For example: go run . search "I can't log in"`)
	}
	data, err := os.ReadFile(*file)
	if err != nil {
		return err
	}
	var texts []string
	for line := range strings.Lines(string(data)) {
		if line = strings.TrimSpace(line); line != "" {
			texts = append(texts, line)
		}
	}
	e, err := loadEncoder(*folder)
	if err != nil {
		return fmt.Errorf("%w\nDownload the model first: go run . download minilm", err)
	}
	start := time.Now()
	matches, err := e.search(question, texts)
	if err != nil {
		return err
	}
	for _, m := range matches[:min(max(*count, 0), len(matches))] {
		fmt.Printf("%.2f  %s\n", m.score, m.text)
	}
	fmt.Printf("Compared %d texts in %v.\n", len(texts), time.Since(start).Round(time.Millisecond))
	return nil
}
