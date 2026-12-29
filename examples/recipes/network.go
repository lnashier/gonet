package main

import (
	"context"
	"fmt"
	"hash/fnv"
	"io"
	"strings"
	"time"

	"github.com/lnashier/gonet"
	"recipes/cooking"
)

const (
	neighbors = 2   // words before and after that the network also sees
	spelling  = 200 // numbers for the spelling of each of them
)

// inputs returns the network's input for each word of a sentence: the spelling
// of the word and its neighbors, and its vector.
func inputs(sentence []cooking.Word) [][]float64 {
	spellings := make([][]float64, len(sentence))
	for i, w := range sentence {
		spellings[i] = spell(w.Text)
	}
	outside := make([]float64, spelling+1)
	outside[spelling] = 1

	all := make([][]float64, len(sentence))
	for i, w := range sentence {
		var input []float64
		for j := i - neighbors; j <= i+neighbors; j++ {
			if j < 0 || j >= len(sentence) {
				input = append(input, outside...)
			} else {
				input = append(input, spellings[j]...)
			}
		}
		all[i] = append(input, w.Vector...)
	}
	return all
}

// spell turns the spelling of a word into numbers. The word, its beginnings and
// its endings each switch on one of them, chosen by a hash. Different ones can
// share a number, but rarely all of them. The last numbers are for capital
// letters, digits and punctuation, and for a place outside of the sentence.
func spell(text string) []float64 {
	numbers := make([]float64, spelling+1)
	const special = 3
	add := func(piece string) {
		h := fnv.New32a()
		h.Write([]byte(piece))
		numbers[h.Sum32()%(spelling-special)] = 1
	}
	lower := strings.ToLower(strings.TrimPrefix(text, "°"))
	add("w:" + lower)
	marked := "^" + lower + "$"
	for n := 2; n <= min(4, len(marked)); n++ {
		add(marked[:n])
		add(marked[len(marked)-n:])
	}
	if text != lower {
		numbers[spelling-3] = 1
	}
	if strings.ContainsAny(text, "0123456789") {
		numbers[spelling-2] = 1
	}
	if !strings.ContainsAny(lower, "abcdefghijklmnopqrstuvwxyz0123456789") {
		numbers[spelling-1] = 1
	}
	return numbers
}

func dataset(recipes []cooking.Recipe) gonet.Dataset {
	var d gonet.Dataset
	for _, r := range recipes {
		for _, s := range r.Sentences {
			d.Inputs = append(d.Inputs, inputs(s)...)
			for _, w := range s {
				d.Targets = append(d.Targets, gonet.OneHot(cooking.LabelNumbers[w.Label], len(cooking.LabelNames)))
			}
		}
	}
	return d
}

// train trains a network to label words, and saves it.
func train(ctx context.Context, out io.Writer, training, validation []cooking.Recipe, seed uint64, name string) error {
	data, valid := dataset(training), dataset(validation)
	nn, err := gonet.New(gonet.Config{
		Inputs: len(data.Inputs[0]),
		Layers: []gonet.Layer{
			{Size: 128, Activation: gonet.ReLU},
			{Size: len(cooking.LabelNames), Activation: gonet.Softmax},
		},
		Seed: seed,
	})
	if err != nil {
		return err
	}
	result, err := nn.Fit(ctx, data, gonet.TrainConfig{
		Loss:       gonet.CrossEntropy,
		Optimizer:  gonet.Adam{LearningRate: 0.001, WeightDecay: 0.01},
		Epochs:     30,
		BatchSize:  64,
		Seed:       seed,
		Validation: &valid,
		Patience:   3,
	})
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "Trained on %d words of %d recipes in %v; best of %d epochs is %d\n",
		len(data.Inputs), len(training), result.Duration.Round(100*time.Millisecond), result.Epochs, result.BestEpoch)
	return nn.SaveFile(name)
}

// labeler labels words with a trained network.
type labeler struct {
	nn      *gonet.Network
	vectors vectorizer
}

func loadLabeler(name string, vectors vectorizer) (*labeler, error) {
	nn, err := gonet.LoadFile(name)
	if err != nil {
		return nil, err
	}
	return &labeler{nn, vectors}, nil
}

// label labels words, after it has added their vectors.
func (l *labeler) label(ctx context.Context, sentences [][]cooking.Word) ([]cooking.Labels, error) {
	if err := l.vectors(ctx, sentences); err != nil {
		return nil, err
	}
	all := make([]cooking.Labels, len(sentences))
	for i, s := range sentences {
		outputs, err := l.nn.PredictBatch(inputs(s))
		if err != nil {
			return nil, err
		}
		for _, output := range outputs {
			all[i].Names = append(all[i].Names, cooking.LabelNames[gonet.Argmax(output)])
			all[i].Sure = append(all[i].Sure, cooking.Sure(output))
		}
	}
	return all, nil
}
