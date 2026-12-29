package main

import (
	"context"
	"fmt"
	"hash/fnv"
	"io"
	"slices"
	"strings"
	"time"

	"github.com/lnashier/gonet"
)

// The kinds of phrases that the corpus labels.
const (
	action     = "Ac"
	actionRest = "Ac2" // the rest of an action, such as "to the boil"
	food       = "F"
	tool       = "T"
	duration   = "D"
	quantity   = "Q"
	foodState  = "Sf" // such as "golden"
	toolState  = "St" // such as a temperature or a size
	foodAction = "Af" // what food does by itself, such as "boils"
	toolAction = "At"
)

// labelNames has the label of words outside of phrases, and two for each kind: -B
// for the first word of a phrase, and -I for the others. A saved network depends
// on their order.
var labelNames = func() []string {
	names := []string{"O"}
	for _, kind := range []string{action, actionRest, food, tool, duration, quantity, foodState, toolState, foodAction, toolAction} {
		names = append(names, kind+"-B", kind+"-I")
	}
	return names
}()

var labelNumbers = func() map[string]int {
	numbers := map[string]int{}
	for i, name := range labelNames {
		numbers[name] = i
	}
	return numbers
}()

// phrase is a range of words of one kind.
type phrase struct {
	kind     string
	from, to int
}

// phrases finds the phrases that labels describe.
func phrases(labels []string) []phrase {
	var all []phrase
	for i, label := range labels {
		kind, part, ok := strings.Cut(label, "-")
		if !ok {
			continue
		}
		if last := len(all) - 1; part == "I" && last >= 0 && all[last].to == i && all[last].kind == kind {
			all[last].to++
			continue
		}
		all = append(all, phrase{kind, i, i + 1})
	}
	return all
}

const (
	neighbors = 2   // words before and after that the network also sees
	spelling  = 200 // numbers for the spelling of each of them
)

// inputs returns the network's input for each word of a sentence: the spelling
// of the word and its neighbors, and its vector.
func inputs(sentence []word) [][]float64 {
	spellings := make([][]float64, len(sentence))
	for i, w := range sentence {
		spellings[i] = spell(w.text)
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
		all[i] = append(input, w.vector...)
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

func dataset(recipes []recipe) gonet.Dataset {
	var d gonet.Dataset
	for _, r := range recipes {
		for _, s := range r.sentences {
			d.Inputs = append(d.Inputs, inputs(s)...)
			for _, w := range s {
				d.Targets = append(d.Targets, gonet.OneHot(labelNumbers[w.label], len(labelNames)))
			}
		}
	}
	return d
}

// train trains a network to label words, and saves it.
func train(ctx context.Context, out io.Writer, training, validation []recipe, seed uint64, name string) error {
	data, valid := dataset(training), dataset(validation)
	nn, err := gonet.New(gonet.Config{
		Inputs: len(data.Inputs[0]),
		Layers: []gonet.Layer{
			{Size: 128, Activation: gonet.ReLU},
			{Size: len(labelNames), Activation: gonet.Softmax},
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

// label returns the label of each word of a sentence, and how sure the network
// is that the word starts an action, or that it does not: from 0.5 to 1. The
// words must have vectors.
func (l *labeler) label(sentence []word) (labels []string, sure []float64, err error) {
	outputs, err := l.nn.PredictBatch(inputs(sentence))
	if err != nil {
		return nil, nil, err
	}
	for _, output := range outputs {
		best := gonet.Argmax(output)
		labels = append(labels, labelNames[best])
		starts := output[labelNumbers[action+"-B"]]
		sure = append(sure, max(starts, 1-starts))
	}
	return labels, sure, nil
}

// score counts phrases to measure how many were found.
type score struct{ right, found, actual int }

// f1 is 1 if exactly the actual phrases were found, and lower for missing and
// for wrong ones.
func (s score) f1() float64 {
	if s.found+s.actual == 0 {
		return 0
	}
	return 2 * float64(s.right) / float64(s.found+s.actual)
}

// test compares the labels of the network with those of the corpus. A phrase is
// right if its kind, start and end are.
func test(out io.Writer, l *labeler, recipes []recipe) error {
	scores := map[string]*score{}
	words, right := 0, 0
	for _, r := range recipes {
		for _, s := range r.sentences {
			got, _, err := l.label(s)
			if err != nil {
				return err
			}
			want := make([]string, len(s))
			for i, w := range s {
				want[i] = w.label
				words++
				if got[i] == want[i] {
					right++
				}
			}
			found, actual := phrases(got), phrases(want)
			for _, kind := range []string{"all", action, food, tool, duration, quantity, foodState, toolState} {
				if scores[kind] == nil {
					scores[kind] = &score{}
				}
				of := func(p phrase) bool { return kind == "all" || p.kind == kind }
				for _, p := range found {
					if of(p) {
						scores[kind].found++
						if slices.Contains(actual, p) {
							scores[kind].right++
						}
					}
				}
				for _, p := range actual {
					if of(p) {
						scores[kind].actual++
					}
				}
			}
		}
	}
	fmt.Fprintf(out, "%d recipes: %.1f%% of %d words have the right label\n", len(recipes), 100*float64(right)/float64(words), words)
	for _, kind := range []struct{ name, title string }{
		{"all", "all phrases"}, {action, "actions"}, {food, "foods"}, {tool, "tools"}, {duration, "times"},
		{quantity, "amounts"}, {foodState, "states of food"}, {toolState, "states of tools, such as temperatures"},
	} {
		fmt.Fprintf(out, "%-40s F1 %.2f, %d in the corpus\n", kind.title, scores[kind.name].f1(), scores[kind.name].actual)
	}
	return nil
}
