package main

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/lnashier/gonet/onnx"
	"github.com/lnashier/gonet/wordpiece"
	"recipes/cooking"
)

// vectorizer sets the vector of each word: a list of numbers for its meaning in
// the text around it.
type vectorizer func(ctx context.Context, sentences [][]cooking.Word) error

// maxParts is how many word parts all-MiniLM-L6-v2 was trained to read.
const maxParts = 256

// loadLanguage loads the language model all-MiniLM-L6-v2.
func loadLanguage(folder string) (vectorizer, error) {
	tokenizer, err := wordpiece.LoadFile(filepath.Join(folder, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	model, err := onnx.LoadFile(filepath.Join(folder, "model.onnx"))
	if err != nil {
		return nil, err
	}

	// read sets the vectors of words that are not too many for the model.
	read := func(ctx context.Context, words []*cooking.Word, counts []int) error {
		texts := make([]string, len(words))
		for i, w := range words {
			texts[i] = w.Text
		}
		batch, err := tokenizer.Encode(maxParts, strings.Join(texts, " "))
		if err != nil {
			return err
		}
		outputs, err := model.Run(ctx, map[string]onnx.Tensor{
			"input_ids":      onnx.Ints(batch.IDs, batch.Shape...),
			"attention_mask": onnx.Ints(batch.Mask, batch.Shape...),
			"token_type_ids": onnx.Ints(batch.Types, batch.Shape...),
		})
		if err != nil {
			return err
		}
		states := outputs["last_hidden_state"].Floats()
		size := len(states) / len(batch.IDs)
		states = states[size:] // without the marker at the start
		for i, w := range words {
			// The model has a vector for each part. Take their average.
			w.Vector = make([]float64, size)
			for j, v := range states[:counts[i]*size] {
				w.Vector[j%size] += float64(v) / float64(counts[i])
			}
			states = states[counts[i]*size:]
		}
		return nil
	}

	return func(ctx context.Context, sentences [][]cooking.Word) error {
		var words []*cooking.Word
		var counts []int
		parts := 2 // the markers at the start and the end
		for _, s := range sentences {
			for i := range s {
				w := &s[i]
				batch, err := tokenizer.Encode(maxParts, w.Text)
				if err != nil {
					return err
				}
				count := len(batch.IDs) - 2
				if parts+count > maxParts {
					if len(words) > 0 {
						if err := read(ctx, words, counts); err != nil {
							return err
						}
					}
					words, counts, parts = nil, nil, 2
				}
				words, counts, parts = append(words, w), append(counts, count), parts+count
			}
		}
		if len(words) == 0 {
			return nil
		}
		return read(ctx, words, counts)
	}, nil
}

func addVectors(ctx context.Context, recipes []cooking.Recipe, vectors vectorizer) error {
	for _, r := range recipes {
		if err := vectors(ctx, r.Sentences); err != nil {
			return fmt.Errorf("%s: %w", r.Name, err)
		}
	}
	return nil
}
