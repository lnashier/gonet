package main

import (
	"context"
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
	"github.com/lnashier/gonet/wordpiece"
)

// maxParts is how many word parts all-MiniLM-L6-v2 was trained to read.
const maxParts = 256

// encoder turns texts into lists of numbers, called vectors. Texts with a
// similar meaning have similar vectors.
type encoder struct {
	words *wordpiece.Tokenizer
	model *onnx.Model
}

func loadEncoder(folder string) (*encoder, error) {
	words, err := wordpiece.LoadFile(filepath.Join(folder, "tokenizer.json"))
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
func (e *encoder) encode(ctx context.Context, text string) ([]float32, error) {
	batch, err := e.words.Encode(maxParts, text)
	if err != nil {
		return nil, err
	}
	outputs, err := e.model.Run(ctx, map[string]onnx.Tensor{
		"input_ids":      onnx.Ints(batch.IDs, batch.Shape...),
		"attention_mask": onnx.Ints(batch.Mask, batch.Shape...),
		"token_type_ids": onnx.Ints(batch.Types, batch.Shape...),
	})
	if err != nil {
		return nil, err
	}

	// The model returns a vector for each part. Their average stands for the text.
	states := outputs["last_hidden_state"].Floats()
	vector := make([]float32, len(states)/len(batch.IDs))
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
func (e *encoder) search(ctx context.Context, question string, texts []string) ([]match, error) {
	q, err := e.encode(ctx, question)
	if err != nil {
		return nil, err
	}
	matches := make([]match, len(texts))
	for i, text := range texts {
		v, err := e.encode(ctx, text) // a service would do this once and keep the vectors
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

func runSearch(ctx context.Context, args []string) error {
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
	matches, err := e.search(ctx, question, texts)
	if err != nil {
		return err
	}
	for _, m := range matches[:min(max(*count, 0), len(matches))] {
		fmt.Printf("%.2f  %s\n", m.score, m.text)
	}
	fmt.Printf("Compared %d texts in %v.\n", len(texts), time.Since(start).Round(time.Millisecond))
	return nil
}
