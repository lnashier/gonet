package wordpiece

import (
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// split returns the numbers of the word parts of a text. It stops after limit
// parts, unless the limit is negative.
func (t *Tokenizer) split(text string, limit int) []int64 {
	s := splitter{Tokenizer: t, limit: limit}
	for _, r := range text {
		if limit >= 0 && len(s.ids) >= limit {
			return s.ids[:limit]
		}
		s.read(r)
	}
	s.endWord()
	if limit >= 0 && len(s.ids) > limit {
		return s.ids[:limit]
	}
	return s.ids
}

type splitter struct {
	*Tokenizer
	limit   int
	ids     []int64
	word    []byte // the letters read so far
	letters int    // how many
}

// read takes the next character of the text, as it was written.
func (s *splitter) read(r rune) {
	if s.clean {
		switch {
		case r == '\t' || r == '\n' || r == '\r':
			r = ' '
		case r == 0 || r == utf8.RuneError || isControl(r):
			return
		}
	}
	chinese := s.chinese && isChinese(r)
	if chinese {
		s.endWord()
	}
	switch {
	case !s.accents || r < 0x80:
		s.add(r)
	case r >= firstKorean && r <= lastKorean:
		// Each syllable has two or three letters.
		i := r - firstKorean
		s.add(0x1100 + i/(21*28))
		s.add(0x1161 + i/28%21)
		if last := i % 28; last > 0 {
			s.add(0x11a7 + last)
		}
	default:
		if plain, ok := withoutAccents()[r]; ok {
			for _, r := range plain {
				s.add(r)
			}
		} else if !unicode.Is(unicode.Mn, r) {
			s.add(r)
		}
	}
	if chinese {
		s.endWord()
	}
}

const firstKorean, lastKorean = 0xac00, 0xd7a3

// add takes the next character after changes.
func (s *splitter) add(r rune) {
	switch {
	case unicode.IsSpace(r):
		s.endWord()
		return
	case isPunctuation(r):
		s.endWord()
		s.word, s.letters = utf8.AppendRune(s.word, r), 1
		s.endWord()
		return
	}
	if s.lower {
		if r == 'İ' {
			// The only letter that becomes two in lower case.
			s.keep('i')
			s.keep('\u0307')
			return
		}
		r = unicode.ToLower(r)
	}
	s.keep(r)
}

// keep adds a letter to the word. Those of a word that is too long do not matter,
// so it does not need memory for them.
func (s *splitter) keep(r rune) {
	if s.letters++; s.letters <= s.longest {
		s.word = utf8.AppendRune(s.word, r)
	}
}

// endWord looks up the parts of the word: always the longest one that is known,
// from left to right.
func (s *splitter) endWord() {
	word, letters := s.word, s.letters
	s.word, s.letters = s.word[:0], 0
	if letters == 0 {
		return
	}
	if letters > s.longest {
		s.ids = append(s.ids, s.unknown)
		return
	}
	before := len(s.ids)
	known := s.first
	for len(word) > 0 {
		end := len(word)
		for end > 0 {
			if id, ok := known[string(word[:end])]; ok {
				s.ids = append(s.ids, id)
				break
			}
			_, size := utf8.DecodeLastRune(word[:end])
			end -= size
		}
		if end == 0 {
			// One unknown part makes the whole word unknown.
			s.ids = append(s.ids[:before], s.unknown)
			return
		}
		word, known = word[end:], s.later
	}
}

func isControl(r rune) bool {
	return r >= 0x7f && r < 0xa0 || r < ' ' || r > 0x7f && unicode.In(r, unicode.Cf, unicode.Co)
}

// isPunctuation reports whether a character is a word of its own. As in BERT,
// that includes all ASCII characters that are not letters or digits.
func isPunctuation(r rune) bool {
	if r < 0x80 {
		return r > ' ' && r < 0x7f && !('0' <= r && r <= '9' || 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z')
	}
	return unicode.IsPunct(r)
}

// isChinese reports whether a character is one of those that BERT treats as a
// word of its own. Japanese uses them too. The gap from 0x2b820 on is not
// intended, but the tokenizers library has it, and models were trained with it.
func isChinese(r rune) bool {
	return r >= 0x3400 && (r <= 0x4dbf || r >= 0x4e00 && r <= 0x9fff || r >= 0xf900 && r <= 0xfaff ||
		r >= 0x20000 && r <= 0x2a6df || r >= 0x2a700 && r <= 0x2b81f || r >= 0x2b920 && r <= 0x2ceaf || r >= 0x2f800 && r <= 0x2fa1f)
}

// withoutAccents returns what is left of each character that contains a mark.
var withoutAccents = sync.OnceValue(func() map[rune]string {
	plain := map[rune]string{}
	for line := range strings.Lines(plainLetters) {
		left, characters, _ := strings.Cut(strings.TrimSuffix(line, "\n"), " ")
		for _, r := range characters {
			plain[r] = left
		}
	}
	return plain
})
