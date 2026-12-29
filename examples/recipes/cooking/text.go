// Package cooking splits text into sentences and words, and turns labeled words
// into steps.
package cooking

import (
	"regexp"
	"strings"
	"unicode"
)

var (
	// A number can have a fraction or a range, such as 1/2 and 25-30. Words can
	// have an apostrophe or a hyphen inside.
	wordPattern = regexp.MustCompile(`\d+(?:[.,/–-]\d+)*|°\s?[CF]\b|\p{L}+(?:['’-]\p{L}+)*|\S`)

	// Numbers and signs in front of a step.
	marker = regexp.MustCompile(`^\s*(?:(?i:step)\s*\d+\s*[:.)]?|\d+[.)](?:\s|$)|[-*•])\s*`)

	// Headings that come before the instructions and after them.
	instructions = regexp.MustCompile(`(?i)^\W*(?:method|instructions|directions|preparation|steps)\W*$`)
	afterwards   = regexp.MustCompile(`(?i)^\W*(?:notes?|tips?|nutrition|ingredients)\W*$`)
)

// Recipe is a recipe from the corpus: sentences of labeled words.
type Recipe struct {
	Name      string
	Sentences [][]Word
}

// Word is one word, number or punctuation mark.
type Word struct {
	Text   string
	Label  string    // from the corpus, or empty
	Vector []float64 // from a language model, or nil

	from, to int // where it is in the text, if it does not come from the corpus
}

func isWordRune(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }

// sentence is a part of the text of a recipe.
type sentence struct {
	text  string
	words []Word // with their places in text
}

// sentences splits the instructions of a recipe. A line never continues the
// sentence of the line before.
func sentences(text string) []sentence {
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	for i, line := range lines {
		if instructions.MatchString(line) {
			lines = lines[i+1:]
			break
		}
	}
	var all []sentence
	for _, line := range lines {
		if afterwards.MatchString(line) {
			break
		}
		line = strings.TrimSpace(line[len(marker.FindString(line)):])
		start := 0
		var words []Word
		depth := 0 // of brackets
		end := func(to int) {
			if text := strings.TrimSpace(line[start:to]); len(words) > 0 && strings.ContainsFunc(text, isWordRune) {
				all = append(all, sentence{text, words})
			}
			words, depth = nil, 0
		}
		for _, place := range wordPattern.FindAllStringIndex(line, -1) {
			if len(words) == 0 {
				start = place[0]
			}
			words = append(words, Word{Text: line[place[0]:place[1]], from: place[0] - start, to: place[1] - start})
			switch line[place[0]:place[1]] {
			case "(":
				depth++
			case ")":
				depth--
			case ".", "!", "?":
				if depth <= 0 && (place[1] == len(line) || line[place[1]] == ' ') {
					end(place[1])
				}
			}
		}
		end(len(line))
	}
	return all
}
