package cooking

import (
	"cmp"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func texts(words []Word) []string {
	var all []string
	for _, w := range words {
		all = append(all, w.Text)
	}
	return all
}

func TestSentences(t *testing.T) {
	text := "Pancakes\n\nIngredients:\n2 eggs\n\nMethod\r\n" +
		"1. Heat the oven to 180°C (Gas 4. Not more!). Bake for 25-30 minutes!\n" +
		"Step 2: Don't stir-fry 1/2 of it. !\n" +
		"- Add 1.5 l of crème fraîche\n\nNotes\nKeeps for a week."
	want := [][]string{
		{"Heat", "the", "oven", "to", "180", "°C", "(", "Gas", "4", ".", "Not", "more", "!", ")", "."},
		{"Bake", "for", "25-30", "minutes", "!"},
		{"Don't", "stir-fry", "1/2", "of", "it", "."},
		{"Add", "1.5", "l", "of", "crème", "fraîche"},
	}
	var got [][]string
	for _, s := range sentences(text) {
		got = append(got, texts(s.words))
		for _, w := range s.words {
			if s.text[w.from:w.to] != w.Text {
				t.Errorf("%q is not at %d to %d of %q", w.Text, w.from, w.to, s.text)
			}
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %q\nwant %q", got, want)
	}
	if got := sentences(" \n. ! \n"); got != nil {
		t.Errorf("without words: got %v", got)
	}
}

func TestPhrases(t *testing.T) {
	got := phrases([]string{"F-I", "F-I", "O", "F-B", "F-B", "T-I", "T-I", "Ac-B", "Ac2-I"})
	want := []phrase{{food, 0, 2}, {food, 3, 4}, {food, 4, 5}, {tool, 5, 7}, {action, 7, 8}, {actionRest, 8, 9}}
	if !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

// labeled reads a sentence with labels in brackets, such as "[Ac Beat] the
// [F eggs].".
func labeled(t *testing.T, marked string) (sentence, []string) {
	t.Helper()
	plain, labels := "", map[int]string{}
	for marked != "" {
		before, rest, ok := strings.Cut(marked, "[")
		plain += before
		if !ok {
			break
		}
		inside, after, _ := strings.Cut(rest, "]")
		kind, text, _ := strings.Cut(inside, " ")
		for i := range len(text) {
			labels[len(plain)+i] = kind + "-I"
		}
		labels[len(plain)] = kind + "-B"
		plain, marked = plain+text, after
	}
	all := sentences(plain)
	if len(all) != 1 {
		t.Fatalf("%q has %d sentences", plain, len(all))
	}
	var names []string
	for _, w := range all[0].words {
		names = append(names, cmp.Or(labels[w.from], "O"))
	}
	return all[0], names
}

func stepsOf(t *testing.T, marked ...string) []Step {
	t.Helper()
	var all []Step
	for _, m := range marked {
		s, labels := labeled(t, m)
		sure := make([]float64, len(labels))
		for i := range sure {
			sure[i] = 1
		}
		all = addSteps(all, s, labels, sure)
	}
	return all
}

func TestSteps(t *testing.T) {
	for _, tt := range []struct {
		marked []string
		want   []string
	}{
		{[]string{"[Ac Fold] the [Ac sifted] [F flour] into the [Ac beaten] [F eggs], then [Ac bake] for [D 25 minutes]."},
			[]string{"Sift the flour.", "Beat the eggs.", "Fold the sifted flour into the beaten eggs.", "Bake for 25 minutes."}},
		// The whole phrase is labeled as a food.
		{[]string{"[Ac Add] the [F beaten eggs] and the [F sifted]."}, []string{"Beat the eggs.", "Add the beaten eggs and the sifted."}},
		// The recipe has the step already.
		{[]string{"[Ac Sift] the [F flour].", "[Ac Add] the [Ac sifted] [F flour]."}, []string{"Sift the flour.", "Add the sifted flour."}},
		// Actions that share what follows.
		{[]string{"[Ac Peel] and [Ac chop] the [F onions], and [Ac fry] them."}, []string{"Peel and chop the onions.", "Fry them."}},
		{[]string{"[Ac Drain], [Ac crumble] and [Ac set aside]."}, []string{"Drain, crumble and set aside."}},
		// Alternatives, purposes and descriptions are not steps of their own.
		{[]string{"[Ac Grease] a [T tin] or [Ac line] it."}, []string{"Grease a tin or line it."}},
		{[]string{"[Ac Let] it [Ac cool] before [Ac serving]."}, []string{"Let it cool before serving."}},
		{[]string{"[Ac Cook], [Ac stirring], until [Sf soft]."}, []string{"Cook, stirring, until soft."}},
		{[]string{"To [Ac make] the [F sauce], [Ac melt] the [F butter]."}, []string{"To make the sauce, melt the butter."}},
		// Conditions belong to the action after them.
		{[]string{"[Ac Fry] the [F onions]; once they are soft, [Ac add] the [F garlic]."}, []string{"Fry the onions.", "Once they are soft, add the garlic."}},
		{[]string{"[Ac Boil] the [F milk], but do not [Ac burn] it."}, []string{"Boil the milk, but do not burn it."}},
		{[]string{"[Ac Boil] the [F milk] and do not [Ac burn] it."}, []string{"Boil the milk.", "Do not burn it."}},
		// A food that was labeled as an action.
		{[]string{"[Ac Whisk] the [F eggs], [F milk] and vanilla [Ac extract]."}, []string{"Whisk the eggs, milk and vanilla extract."}},
		{[]string{"[Ac Cook] it ([D 5 minutes], and [Ac stir]), then [Ac serve]."}, []string{"Cook it (5 minutes, and stir).", "Serve."}},
		{[]string{"The [F dough] should be [Sf soft]."}, []string{"The dough should be soft."}},
	} {
		var got []string
		for _, s := range stepsOf(t, tt.marked...) {
			got = append(got, s.Text)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%q:\ngot  %q\nwant %q", tt.marked, got, tt.want)
		}
	}
}

func TestStepParts(t *testing.T) {
	got := stepsOf(t,
		"[Ac Fry] [Q 2 tablespoons] of [F onion paste] with [F salt] in a [T pan] over medium heat for [D 5 minutes] until golden brown, then [Ac bake] at 180 °C / Gas 4.",
		"The [F paste] burns easily.")
	source := "Fry 2 tablespoons of onion paste with salt in a pan over medium heat for 5 minutes until golden brown, then bake at 180 °C / Gas 4."
	want := []Step{
		{
			Text: "Fry 2 tablespoons of onion paste with salt in a pan over medium heat for 5 minutes until golden brown.", Actions: []string{"fry"},
			Foods: []Food{{"onion paste", "2 tablespoons"}, {Name: "salt"}}, Tools: []string{"pan"}, Times: []string{"5 minutes"},
			Temperature: "medium heat", Until: "golden brown", Source: source,
		},
		{Text: "Bake at 180 °C / Gas 4.", Actions: []string{"bake"}, Temperature: "180 °C / Gas 4", Notes: []string{"The paste burns easily."}, Source: source},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got  %+v\nwant %+v", got, want)
	}
}

func TestTemperatures(t *testing.T) {
	for text, want := range map[string]string{
		"Heat to 180°C.": "180°C", "Heat to 180 C / Gas mark 4 now": "180 C / Gas mark 4", "Heat to 350 degrees F.": "350 degrees F",
		"Set it to gas 6": "gas 6", "Fry over medium-high heat": "medium-high heat", "Add 180 cups": "", "Heat 2 cakes": "", "Heat the oil": "",
	} {
		if got := temperature.FindString(text); got != want {
			t.Errorf("%q: got %q, want %q", text, got, want)
		}
	}
}

// Whatever the labels are, no word of the recipe may be lost, moved or invented,
// except for words that connect two steps.
func TestNothingIsLost(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 0))
	vocabulary := strings.Fields("add the beaten eggs , and then or ; ( ) not until in once 180 °C chopped bring stirring to onion heat 5 minutes")
	for range 20000 {
		var words []string
		for range 1 + rng.IntN(15) {
			words = append(words, vocabulary[rng.IntN(len(vocabulary))])
		}
		for _, s := range sentences(strings.Join(words, " ")) {
			labels, sure := make([]string, len(s.words)), make([]float64, len(s.words))
			for i := range labels {
				labels[i] = LabelNames[rng.IntN(len(LabelNames))]
				if rng.IntN(3) == 0 {
					labels[i] = action + "-B"
				}
			}
			var got []string
			for _, step := range addSteps(nil, s, labels, sure) {
				if !step.Implied {
					got = append(got, essential(step.Text)...)
				}
			}
			if want := essential(s.text); !slices.Equal(got, want) {
				t.Fatalf("%q with %v:\ngot  %q\nwant %q", s.text, labels, got, want)
			}
		}
	}
}

func essential(text string) []string {
	var all []string
	for _, w := range wordPattern.FindAllString(strings.ToLower(text), -1) {
		if !isConnector(w) {
			all = append(all, w)
		}
	}
	return all
}
