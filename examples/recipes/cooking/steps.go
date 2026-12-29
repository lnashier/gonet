package cooking

import (
	"context"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Step is one thing to do. All its texts come from the recipe, except for the
// verb of an implied step.
type Step struct {
	Number      int      `json:"number"`
	Text        string   `json:"text"`
	Actions     []string `json:"actions,omitempty"` // usually one, but "peel and chop" stays together
	Foods       []Food   `json:"foods,omitempty"`
	Tools       []string `json:"tools,omitempty"`
	Times       []string `json:"times,omitempty"`
	Temperature string   `json:"temperature,omitempty"`
	Until       string   `json:"until,omitempty"`
	Notes       []string `json:"notes,omitempty"`   // sentences after it without an action
	Implied     bool     `json:"implied,omitempty"` // the recipe only mentions it, as in "the sifted flour"
	Unsure      bool     `json:"unsure,omitempty"`  // the network was not sure which words are actions
	Source      string   `json:"source"`            // the sentence it comes from
}

// Food is something that a step uses, with its amount if the step says it.
type Food struct {
	Name   string `json:"name"`
	Amount string `json:"amount,omitempty"`
}

// sureEnough is how sure the network must be about every word of a step whether
// it is an action. That decides where a step starts and ends.
const sureEnough = 0.7

// Steps takes the text of a recipe apart. Steps are in the order of the text.
func Steps(ctx context.Context, label Labeler, text string) ([]Step, error) {
	parts := sentences(text)
	words := make([][]Word, len(parts))
	for i, s := range parts {
		words[i] = s.words
	}
	labels, err := label(ctx, words)
	if err != nil {
		return nil, err
	}
	var all []Step
	for i, s := range parts {
		all = addSteps(all, s, labels[i].Names, labels[i].Sure)
	}
	for i := range all {
		all[i].Number = i + 1
	}
	return all, nil
}

// addSteps adds the steps of a sentence to those before it.
func addSteps(all []Step, s sentence, labels []string, sure []float64) []Step {
	found := phrases(labels)
	clauses := split(s, found)
	if len(clauses) == 0 {
		if last := len(all) - 1; last >= 0 {
			all[last].Notes = append(all[last].Notes, s.text)
			return all
		}
		return append(all, Step{Text: s.text, Source: s.text})
	}
	for _, c := range clauses {
		all = append(all, preparations(all, s, c, found)...)
		all = append(all, newStep(s, c, found, sure))
	}
	return all
}

// clause is a part of a sentence with its own action.
type clause struct {
	from, to int // words
	actions  []phrase
}

// split cuts a sentence into clauses. Without an action, it returns none.
func split(s sentence, found []phrase) []clause {
	var clauses []clause
	for _, p := range found {
		if p.kind != action || !isInstruction(s.words, p.from) {
			continue
		}
		if len(clauses) == 0 {
			clauses = append(clauses, clause{from: 0, to: len(s.words), actions: []phrase{p}})
			continue
		}
		last := &clauses[len(clauses)-1]
		previous := last.actions[len(last.actions)-1]
		end, start, ok := cut(s.words, previous.to, p.from)
		if !ok {
			continue // "let it cool" is one action, and so is "grease or line"
		}
		if end == previous.to && previous.to-previous.from == 1 && len(last.actions) == bareActions(s.words, *last) {
			// The action before has nothing of its own, as in "peel and chop the
			// onions". Both need what follows.
			last.actions = append(last.actions, p)
			continue
		}
		last.to = end
		clauses = append(clauses, clause{from: start, to: len(s.words), actions: []phrase{p}})
	}
	return clauses
}

// bareActions returns how many actions a clause has if all of them are next to
// each other from its start, and 0 otherwise.
func bareActions(words []Word, c clause) int {
	at := c.from
	for _, a := range c.actions {
		for at < a.from {
			if !isConnector(words[at].Text) {
				return 0
			}
			at++
		}
		at = a.to
	}
	return len(c.actions)
}

// notInstructions are words before a verb that make it something else than an
// instruction: a description, a condition or a purpose.
var notInstructions = map[string]bool{
	"the": true, "a": true, "an": true, "some": true, "with": true, "of": true, "your": true, "any": true, "all": true,
	"to": true, "until": true, "if": true, "when": true, "once": true, "before": true, "after": true, "while": true,
	"as": true, "you": true, "is": true, "are": true, "be": true, "been": true, "has": true, "have": true, "for": true,
	"by": true, "it": true, "they": true, "just": true, "well": true, "without": true, "at": true, "on": true, "in": true,
}

// endsLikeState has the instructions that end like a state, such as "chopped".
var endsLikeState = map[string]bool{
	"shred": true, "feed": true, "need": true, "embed": true, "knead": true, "spread": true, "bread": true, "thread": true,
}

// isInstruction reports whether the verb at position i tells someone to do
// something. "Chop" and "bring" do, but "chopped" and "stirring" do not.
func isInstruction(words []Word, i int) bool {
	verb := strings.ToLower(words[i].Text)
	if !strings.ContainsFunc(verb, unicode.IsLetter) {
		return false
	}
	if strings.HasSuffix(verb, "ing") && verb != "bring" || strings.HasSuffix(verb, "ed") && !endsLikeState[verb] ||
		base[verb] != "" || verb == "ground" || verb == "frozen" {
		return false
	}
	return i == 0 || !notInstructions[strings.ToLower(words[i-1].Text)]
}

func isConnector(text string) bool {
	switch strings.ToLower(text) {
	case ",", ";", ".", ":", "and", "then", "&":
		return true
	}
	return false
}

// openers are words that start a condition or a place for the next action, such
// as "once the onions are soft, add the garlic".
var openers = map[string]bool{
	"once": true, "when": true, "if": true, "after": true, "while": true, "meanwhile": true, "as": true, "in": true,
	"using": true, "with": true, "before": true,
}

// cut finds where a new clause starts between two actions. The first ends before
// word end, and the second starts with word start. It returns false if both
// belong together.
func cut(words []Word, from, to int) (end, start int, ok bool) {
	type place struct{ end, start int }
	var places []place
	depth := 0
	for i := from; i < to; i++ {
		switch text := strings.ToLower(words[i].Text); {
		case text == "(":
			depth++
		case text == ")":
			depth--
		case depth == 0 && text == "or":
			places = nil
			if i == to-1 {
				return 0, 0, false
			}
		case depth == 0 && isConnector(text):
			next := i + 1
			for next < to && isConnector(words[next].Text) {
				next++
			}
			places = append(places, place{i, next})
			i = next - 1
		}
	}
	if len(places) == 0 || depth != 0 {
		return 0, 0, false
	}
	for _, p := range places[:len(places)-1] {
		if openers[strings.ToLower(words[p.start].Text)] {
			return p.end, p.start, true
		}
	}
	last := places[len(places)-1]
	for i := last.start; i < to; i++ {
		// A list of foods goes on, as in "whisk the eggs, milk and vanilla", if
		// there is anything but adverbs before the verb.
		if text := strings.ToLower(words[i].Text); i == last.start && openers[text] {
			break
		} else if !strings.HasSuffix(text, "ly") && !adverbs[text] {
			return 0, 0, false
		}
	}
	return last.end, last.start, true
}

// adverbs can come before a verb, like those that end in "ly".
var adverbs = map[string]bool{
	"again": true, "also": true, "do": true, "don't": true, "don’t": true, "first": true, "just": true, "never": true,
	"next": true, "not": true, "now": true, "please": true, "so": true, "soon": true, "well": true,
}

var (
	temperature = regexp.MustCompile(`(?i)\b\d+(?:[-–]\d+)?\s?(?:°\s?[CF]?|degrees?(?:\s[CF]\b)?|[CF]\b)(?:\s*/\s*gas(?:\smark)?\s\d+)?|\bgas(?:\smark)?\s\d+|\b(?:very\s)?(?:low|medium|high|gentle)(?:[- ](?:low|high))?\sheat\b`)
	until       = regexp.MustCompile(`(?i)\buntil\s+([^.;]+)`)
)

func newStep(s sentence, c clause, found []phrase, sure []float64) Step {
	from, to := s.words[c.from].from, s.words[c.to-1].to
	text := strings.TrimRight(s.text[from:to], " ,;:")
	step := Step{Text: asSentence(text), Source: s.text, Temperature: temperature.FindString(text)}
	if m := until.FindStringSubmatch(text); m != nil {
		step.Until = strings.TrimSpace(m[1])
	}
	for _, a := range c.actions {
		step.Actions = append(step.Actions, strings.ToLower(s.of(a)))
	}
	for i, p := range found {
		if p.from < c.from || p.to > c.to {
			continue
		}
		switch p.kind {
		case food:
			f := Food{Name: s.of(p)}
			if i > 0 && found[i-1].kind == quantity && found[i-1].from >= c.from && onlySmallWords(s.words[found[i-1].to:p.from]) {
				f.Amount = s.of(found[i-1])
			}
			if !slices.Contains(step.Foods, f) {
				step.Foods = append(step.Foods, f)
			}
		case tool:
			if t := s.of(p); !slices.Contains(step.Tools, t) {
				step.Tools = append(step.Tools, t)
			}
		case duration:
			step.Times = append(step.Times, s.of(p))
		}
	}
	step.Unsure = slices.Min(sure[c.from:c.to]) < sureEnough
	return step
}

// of returns the text of a phrase.
func (s sentence) of(p phrase) string { return s.text[s.words[p.from].from:s.words[p.to-1].to] }

func onlySmallWords(words []Word) bool {
	for _, w := range words {
		if t := strings.ToLower(w.Text); t != "of" && t != "the" {
			return false
		}
	}
	return true
}

func asSentence(text string) string {
	first, size := utf8.DecodeRuneInString(text)
	text = string(unicode.ToUpper(first)) + text[size:]
	if !strings.ContainsAny(text[len(text)-1:], ".!?") {
		text += "."
	}
	return text
}

// base has the verbs of implied steps. Forms that often describe how a food is
// sold, such as "dried" and "minced", are left out.
var base = map[string]string{
	"beaten": "beat", "chopped": "chop", "crumbled": "crumble", "crushed": "crush", "deseeded": "deseed", "diced": "dice",
	"drained": "drain", "grated": "grate", "halved": "halve", "mashed": "mash", "melted": "melt", "peeled": "peel",
	"quartered": "quarter", "rinsed": "rinse", "sieved": "sieve", "sifted": "sift", "sliced": "slice", "soaked": "soak",
	"toasted": "toast", "trimmed": "trim", "washed": "wash", "whisked": "whisk",
}

// preparations returns the steps that a clause implies: "fold in the sifted
// flour" needs someone to sift it first. It leaves out those that the recipe has
// already.
func preparations(before []Step, s sentence, c clause, found []phrase) []Step {
	var steps []Step
	for _, p := range found {
		if p.kind != food || p.from <= c.from || p.to > c.to {
			continue
		}
		verb := base[strings.ToLower(s.words[p.from-1].Text)]
		if first := base[strings.ToLower(s.words[p.from].Text)]; first != "" && p.to-p.from > 1 {
			// The network took "beaten eggs" as the name of a food.
			verb = first
			p.from++
		}
		if verb == "" {
			continue
		}
		done := func(earlier Step) bool { return slices.Contains(earlier.Actions, verb) }
		if slices.ContainsFunc(before, done) || slices.ContainsFunc(steps, done) {
			continue
		}
		steps = append(steps, Step{
			Text: asSentence(verb + " the " + s.of(p)), Actions: []string{verb}, Foods: []Food{{Name: s.of(p)}},
			Implied: true, Source: s.text,
		})
	}
	return steps
}

// PrintSteps prints steps for people.
func PrintSteps(out io.Writer, steps []Step) {
	for _, s := range steps {
		fmt.Fprintf(out, "%d. %s", s.Number, s.Text)
		if s.Implied {
			fmt.Fprint(out, " (implied)")
		}
		if s.Unsure {
			fmt.Fprint(out, " (not sure)")
		}
		fmt.Fprintln(out)
		for _, note := range s.Notes {
			fmt.Fprintf(out, "   Note: %s\n", note)
		}
	}
}
