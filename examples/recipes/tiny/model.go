// Package tiny labels the words of recipes with a network that fits on phones. It
// needs no language model, and only gonet and the standard library.
//
// The functions that a phone needs, Open and Model.Steps, only use types that
// tools such as gomobile can pass to Swift and Kotlin.
package tiny

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/lnashier/gonet"
	"recipes/cooking"
)

// Model labels words and finds steps. Any number of goroutines can use it.
type Model struct {
	nn   *gonet.Network
	file []byte
}

// Train trains a model. It takes about 1 GB of memory for the corpus, because it
// keeps all numbers of all words, although most are 0. Using a model does not.
func Train(ctx context.Context, training, validation []cooking.Recipe, seed uint64) (*Model, gonet.Result, error) {
	valid := dataset(validation)
	nn, err := gonet.New(gonet.Config{
		Inputs: inputs,
		Layers: []gonet.Layer{
			{Size: 16, Activation: gonet.ReLU},
			{Size: len(cooking.LabelNames), Activation: gonet.Softmax},
		},
		Seed: seed,
	})
	if err != nil {
		return nil, gonet.Result{}, err
	}
	result, err := nn.Fit(ctx, dataset(training), gonet.TrainConfig{
		Loss:       gonet.CrossEntropy,
		Optimizer:  gonet.Adam{LearningRate: 0.001, WeightDecay: 0.01},
		Epochs:     30,
		BatchSize:  64,
		Seed:       seed,
		Validation: &valid,
		Patience:   3,
	})
	if err != nil {
		return nil, gonet.Result{}, err
	}
	file, err := shrink(nn)
	if err != nil {
		return nil, gonet.Result{}, err
	}
	// Continue with the rounded weights, so that tests measure what a phone has.
	m, err := Open(file)
	return m, result, err
}

func dataset(recipes []cooking.Recipe) gonet.Dataset {
	var d gonet.Dataset
	for _, r := range recipes {
		for _, s := range r.Sentences {
			before := 0
			for i, w := range s {
				input := make([]float64, inputs)
				setInput(input, s, i, before)
				before = cooking.LabelNumbers[w.Label]
				d.Inputs = append(d.Inputs, input)
				d.Targets = append(d.Targets, gonet.OneHot(before, len(cooking.LabelNames)))
			}
		}
	}
	return d
}

// Open reads a model from the content of a file.
func Open(file []byte) (*Model, error) {
	nn, err := expand(file)
	if err != nil {
		return nil, err
	}
	return &Model{nn, bytes.Clone(file)}, nil
}

// File returns the content of a file for Open.
func (m *Model) File() []byte { return bytes.Clone(m.file) }

// Label labels words from left to right. Each label helps to find the next.
func (m *Model) Label(ctx context.Context, sentences [][]cooking.Word) ([]cooking.Labels, error) {
	all := make([]cooking.Labels, len(sentences))
	input := make([]float64, inputs)
	for i, s := range sentences {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		before := 0
		for j := range s {
			setInput(input, s, j, before)
			output, err := m.nn.Predict(input)
			if err != nil {
				return nil, err
			}
			best := 0 // the label of words outside of phrases can follow any other
			for label, value := range output {
				if value > output[best] && canFollow(before, label) {
					best = label
				}
			}
			before = best
			all[i].Names = append(all[i].Names, cooking.LabelNames[best])
			all[i].Sure = append(all[i].Sure, cooking.Sure(output))
		}
	}
	return all, nil
}

// canFollow reports whether a label can come after another. One for the rest of a
// phrase needs a phrase of the same kind before it.
func canFollow(before, label int) bool {
	kind, rest := strings.CutSuffix(cooking.LabelNames[label], "-I")
	return !rest || strings.HasPrefix(cooking.LabelNames[before], kind+"-")
}

// Steps returns the steps of a recipe as JSON: a list of cooking.Step.
func (m *Model) Steps(text string) (string, error) {
	if strings.TrimSpace(text) == "" {
		return "", errors.New("the recipe is empty")
	}
	steps, err := cooking.Steps(context.Background(), m.Label, text)
	if err != nil {
		return "", err
	}
	data, err := json.Marshal(steps)
	return string(data), err
}
