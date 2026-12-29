package tiny

import (
	"hash/fnv"
	"strings"

	"recipes/cooking"
)

const (
	neighbors = 1    // words before and after that the network also sees
	spelling  = 1600 // numbers for the spelling of each of them
	perWord   = spelling + 1
)

var (
	inputs  = (2*neighbors+1)*perWord + len(cooking.LabelNames)
	outputs = len(cooking.LabelNames)
)

// setInput sets the network's input for word i of a sentence: the spelling of
// the word and its neighbors, and the label of the word before. Almost all of its
// numbers are 0.
func setInput(input []float64, sentence []cooking.Word, i, before int) {
	clear(input)
	for j := i - neighbors; j <= i+neighbors; j++ {
		if j < 0 || j >= len(sentence) {
			input[spelling] = 1
		} else {
			spell(input[:spelling], sentence[j].Text)
		}
		input = input[perWord:]
	}
	input[before] = 1
}

// spell turns the spelling of a word into numbers. The word, its beginnings and
// its endings each switch on one of them, chosen by a hash. The last three are for
// capital letters, digits and punctuation.
func spell(numbers []float64, text string) {
	special := len(numbers) - 3
	add := func(piece string) {
		h := fnv.New32a()
		h.Write([]byte(piece))
		numbers[h.Sum32()%uint32(special)] = 1
	}
	// Numbers look the same if they have the same length: 180 and 200 are both 000.
	lower := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' {
			return '0'
		}
		return r
	}, strings.ToLower(strings.TrimPrefix(text, "°")))
	add("w:" + lower)
	marked := "^" + lower + "$"
	for n := 2; n <= min(4, len(marked)); n++ {
		add(marked[:n])
		add(marked[len(marked)-n:])
	}
	if strings.ToLower(text) != text {
		numbers[special] = 1
	}
	if strings.Contains(lower, "0") {
		numbers[special+1] = 1
	}
	if !strings.ContainsAny(lower, "abcdefghijklmnopqrstuvwxyz0") {
		numbers[special+2] = 1
	}
}
