package main

import (
	"fmt"
	"os"
	"strings"
	"unicode"
)

// wordPiece turns English text into the numbers that BERT models take. It knows
// a list of words and parts of words, and splits longer words into these. This
// is a small version: it removes the accents of common Latin letters only.
type wordPiece struct {
	numbers               map[string]int64
	unknown, first, after int64
}

func loadWordPiece(name string) (*wordPiece, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	w := &wordPiece{numbers: map[string]int64{}}
	for i, line := range strings.Split(strings.TrimSuffix(string(data), "\n"), "\n") {
		w.numbers[strings.TrimSuffix(line, "\r")] = int64(i)
	}
	for part, number := range map[string]*int64{"[UNK]": &w.unknown, "[CLS]": &w.first, "[SEP]": &w.after} {
		n, ok := w.numbers[part]
		if !ok {
			return nil, fmt.Errorf("%s has no %s", name, part)
		}
		*number = n
	}
	return w, nil
}

// split returns the numbers of the word parts of a text, at most limit of them.
func (w *wordPiece) split(text string, limit int) []int64 {
	ids := []int64{w.first}
	for _, word := range words(text) {
		ids = append(ids, w.parts(word)...)
	}
	ids = ids[:min(len(ids), limit-1)]
	return append(ids, w.after)
}

// words splits a text at spaces and punctuation, in lower case.
func words(text string) []string {
	var spaced strings.Builder
	for _, r := range strings.ToLower(text) {
		if plain, ok := accents[r]; ok {
			r = plain
		}
		switch {
		case unicode.IsSpace(r):
			spaced.WriteByte(' ')
		case r == 0 || r == unicode.ReplacementChar || unicode.In(r, unicode.C, unicode.Mn):
			// Left out.
		case punctuation(r) || unicode.Is(unicode.Han, r):
			spaced.WriteString(" " + string(r) + " ")
		default:
			spaced.WriteRune(r)
		}
	}
	return strings.Fields(spaced.String())
}

func punctuation(r rune) bool {
	return r > ' ' && r < 0x7f && !unicode.IsLetter(r) && !unicode.IsDigit(r) || unicode.IsPunct(r)
}

// parts splits a word into the longest parts that the list has, from left to
// right. All but the first are listed with ## in front.
func (w *wordPiece) parts(word string) []int64 {
	letters := []rune(word)
	if len(letters) > 100 {
		return []int64{w.unknown}
	}
	var ids []int64
	for start := 0; start < len(letters); {
		prefix := ""
		if start > 0 {
			prefix = "##"
		}
		end := len(letters)
		for ; end > start; end-- {
			if id, ok := w.numbers[prefix+string(letters[start:end])]; ok {
				ids = append(ids, id)
				break
			}
		}
		if end == start {
			return []int64{w.unknown}
		}
		start = end
	}
	return ids
}

// accents has the plain letter for common letters with an accent.
var accents = map[rune]rune{}

func init() {
	for plain, letters := range map[rune]string{
		'a': "àáâãäåāăą", 'c': "çćĉċč", 'd': "ď", 'e': "èéêëēĕėęě", 'g': "ĝğġģ", 'h': "ĥ", 'i': "ìíîïĩīĭį", 'j': "ĵ",
		'k': "ķ", 'l': "ĺļľ", 'n': "ñńņň", 'o': "òóôõöōŏő", 'r': "ŕŗř", 's': "śŝşš", 't': "ţť", 'u': "ùúûüũūŭůűų",
		'w': "ŵ", 'y': "ýÿŷ", 'z': "źżž",
	} {
		for _, r := range letters {
			accents[r] = plain
		}
	}
}
