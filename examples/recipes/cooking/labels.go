package cooking

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"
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

// LabelNames has the label of words outside of phrases, and two for each kind: -B
// for the first word of a phrase, and -I for the others. A saved network depends
// on their order.
var LabelNames = func() []string {
	names := []string{"O"}
	for _, kind := range []string{action, actionRest, food, tool, duration, quantity, foodState, toolState, foodAction, toolAction} {
		names = append(names, kind+"-B", kind+"-I")
	}
	return names
}()

// LabelNumbers has the position of each label in LabelNames.
var LabelNumbers = func() map[string]int {
	numbers := map[string]int{}
	for i, name := range LabelNames {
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

// Labels are the labels of the words of a sentence.
type Labels struct {
	Names []string
	// Sure is how sure the network is that a word starts an action, or that it
	// does not: from 0.5 to 1.
	Sure []float64
}

// Labeler labels the words of sentences that follow each other.
type Labeler func(ctx context.Context, sentences [][]Word) ([]Labels, error)

// Sure returns how sure a network is about a word, for Labels, from its output
// for each label.
func Sure(output []float64) float64 {
	starts := output[LabelNumbers[action+"-B"]]
	return max(starts, 1-starts)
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

// Test compares the labels of the network with those of the corpus. A phrase is
// right if its kind, start and end are.
func Test(ctx context.Context, out io.Writer, label Labeler, recipes []Recipe) error {
	scores := map[string]*score{}
	words, right := 0, 0
	for _, r := range recipes {
		labels, err := label(ctx, r.Sentences)
		if err != nil {
			return err
		}
		for i, s := range r.Sentences {
			got := labels[i].Names
			want := make([]string, len(s))
			for i, w := range s {
				want[i] = w.Label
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
