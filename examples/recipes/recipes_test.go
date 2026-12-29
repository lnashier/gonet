package main

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func texts(words []word) []string {
	var all []string
	for _, w := range words {
		all = append(all, w.text)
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
			if s.text[w.from:w.to] != w.text {
				t.Errorf("%q is not at %d to %d of %q", w.text, w.from, w.to, s.text)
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
		names = append(names, cmpOr(labels[w.from], "O"))
	}
	return all[0], names
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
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
				labels[i] = labelNames[rng.IntN(len(labelNames))]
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

// fakeVectors gives every word a vector that depends on its spelling only.
func fakeVectors(_ context.Context, sentences [][]word) error {
	for _, s := range sentences {
		for i := range s {
			h := fnv.New64()
			h.Write([]byte(strings.ToLower(s[i].text)))
			rng := rand.New(rand.NewPCG(h.Sum64(), 0))
			s[i].vector = []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		}
	}
	return nil
}

// madeUp writes a corpus of simple recipes.
func madeUp(t *testing.T, folder string) {
	verbs, foods, tools := []string{"Chop", "Fry", "Boil", "Mix"}, []string{"onions", "eggs", "rice", "carrots"}, []string{"pan", "bowl", "pot"}
	rng := rand.New(rand.NewPCG(1, 0))
	for _, name := range []string{"r-100.zip", "r-200.zip"} {
		var file bytes.Buffer
		archive := zip.NewWriter(&file)
		for i := range 40 {
			w, err := archive.Create(fmt.Sprintf("x/recipe-%d.list", i))
			if err != nil {
				t.Fatal(err)
			}
			for step := range 5 {
				for j, line := range []string{
					verbs[rng.IntN(4)] + " VV0 Ac-B", "the AT O", foods[rng.IntN(4)] + " NN1 F-B", "in II O", "a AT O", tools[rng.IntN(3)] + " NN1 T-B",
					"for IF O", fmt.Sprint(rng.IntN(60), " MC D-B"), "minutes NN D-I", ". . O",
				} {
					fmt.Fprintf(w, "%d 1 %d %s\n", step+1, j, line)
				}
			}
			fmt.Fprintln(w, "6 1 1 word") // incomplete, as two lines of the corpus
		}
		if _, err := archive.Create("x/recipe-0.flow"); err != nil {
			t.Fatal(err)
		}
		if err := archive.Close(); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(folder, name), file.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestTrain(t *testing.T) {
	folder := t.TempDir()
	madeUp(t, folder)
	recipes, err := readCorpus(folder)
	if err != nil {
		t.Fatal(err)
	}
	if len(recipes) != 80 || len(recipes[0].sentences) != 5 || len(recipes[0].sentences[0]) != 10 {
		t.Fatalf("got %d recipes, the first is %v", len(recipes), recipes[0])
	}
	if err := addVectors(t.Context(), recipes, fakeVectors); err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(folder, "labels.json")
	var out bytes.Buffer
	if err := train(t.Context(), &out, recipes[:60], recipes[60:70], 1, name); err != nil {
		t.Fatal(err)
	}
	l, err := loadLabeler(name, fakeVectors)
	if err != nil {
		t.Fatal(err)
	}
	if err := test(&out, l, recipes[70:]); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "100.0% of 500 words") {
		t.Errorf("the network did not learn a simple corpus:\n%s", &out)
	}

	steps, err := l.steps(t.Context(), "Chop the onions in a bowl for 5 minutes. Fry the eggs in a pan for 7 minutes.")
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) != 2 || steps[1].Number != 2 || steps[1].Text != "Fry the eggs in a pan for 7 minutes." || !slices.Equal(steps[1].Times, []string{"7 minutes"}) {
		t.Errorf("got %+v", steps)
	}
	if _, err := json.Marshal(steps); err != nil {
		t.Error(err)
	}
	printSteps(&out, steps)
	if !strings.Contains(out.String(), "\n2. Fry the eggs in a pan for 7 minutes.") {
		t.Errorf("got %s", &out)
	}
}

func TestReadListErrors(t *testing.T) {
	for _, content := range []string{"", "1 1 1 Bake VV0 Xx-B\n"} {
		if _, err := readList(strings.NewReader(content)); err == nil {
			t.Errorf("%q: got no error", content)
		}
	}
	if _, err := readCorpus(t.TempDir()); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing corpus: got %v, want ErrNotExist", err)
	}
}

func TestCommands(t *testing.T) {
	for _, tt := range []struct {
		in   string
		args []string
	}{
		{args: nil}, {args: []string{"cook"}}, {args: []string{"steps", "a", "b"}}, {args: []string{"steps"}}, {" \n", []string{"steps"}},
		{strings.Repeat("a", maxText+1), []string{"steps"}}, {args: []string{"steps", filepath.Join(t.TempDir(), "missing")}},
	} {
		if err := run(t.Context(), tt.args, strings.NewReader(tt.in), &bytes.Buffer{}); err == nil {
			t.Errorf("%q: got no error", tt.args)
		}
	}
}
