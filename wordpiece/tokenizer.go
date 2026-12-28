// Package wordpiece turns text into the numbers that language models such as
// BERT take. Load the tokenizer.json file that comes with a model with
// [LoadFile], and convert texts with [Tokenizer.Encode].
//
// The results are those of the tokenizers library by Hugging Face, with one
// deliberate difference: markers such as [SEP] in a text are ordinary characters
// here, so that the users of a service cannot change how a model reads a text.
// Rare marks that Unicode added in recent years can differ as well.
//
// Errors are those of package gonet; check them with errors.Is.
package wordpiece

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/lnashier/gonet"
)

// Tokenizer splits text into the word parts that a model knows. Any number of
// goroutines may use it at the same time.
type Tokenizer struct {
	first, later map[string]int64 // parts at the start of a word, and after it
	names        map[int64]string
	unknown      int64
	filling      int64 // the number for filling up a batch
	longest      int   // the most letters of a word that is not unknown

	clean, chinese, accents, lower bool // what to change in a text

	single, pair []piece
}

// piece is a part of what a model takes: a marker, or a text.
type piece struct {
	text    int // which text, or -1 for a marker
	numbers []int64
	kind    int64
}

// Batch has the inputs of a model for one or more texts, one after the other.
type Batch struct {
	IDs   []int64 // the numbers of the word parts
	Mask  []int64 // 1 for word parts, and 0 where a text was filled up
	Types []int64 // 1 for the second text of a pair, for most models
	Shape []int   // the number of texts, and of word parts of each
	Cut   []bool  // whether each text, or pair, was longer than the limit
}

// file is the part of a tokenizer.json file that matters here.
type file struct {
	Model json.RawMessage `json:"model"`
	Added []struct {
		ID      int64  `json:"id"`
		Content string `json:"content"`
	} `json:"added_tokens"`
	Padding *struct {
		ID int64 `json:"pad_id"`
	} `json:"padding"`
	Normalizer *struct {
		Type      string `json:"type"`
		Clean     bool   `json:"clean_text"`
		Chinese   bool   `json:"handle_chinese_chars"`
		Accents   *bool  `json:"strip_accents"`
		Lowercase bool   `json:"lowercase"`
	} `json:"normalizer"`
	Splitter *struct {
		Type string `json:"type"`
	} `json:"pre_tokenizer"`
	Markers json.RawMessage `json:"post_processor"`
}

// Load reads a tokenizer.json file. It returns gonet.ErrModel if the file is
// invalid, and gonet.ErrUnsupported if the model splits text in another way. It
// reads r to the end, so limit the size of files that you do not trust.
func Load(r io.Reader) (*Tokenizer, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("wordpiece: load: %w", err)
	}
	t, err := newTokenizer(data)
	if err != nil {
		if !errors.Is(err, gonet.ErrUnsupported) {
			err = fmt.Errorf("%w: %w", gonet.ErrModel, err)
		}
		return nil, fmt.Errorf("wordpiece: load: %w", err)
	}
	return t, nil
}

// LoadFile reads a tokenizer.json file. See Load.
func LoadFile(name string) (*Tokenizer, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, fmt.Errorf("wordpiece: load: %w", err)
	}
	defer f.Close()
	t, err := Load(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return t, nil
}

func newTokenizer(data []byte) (*Tokenizer, error) {
	var f file
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, err
	}

	// Look at the kind of model first, because others have another vocabulary.
	var kind struct {
		Type   string  `json:"type"`
		Prefix *string `json:"continuing_subword_prefix"`
		Limit  *int    `json:"max_input_chars_per_word"`
	}
	if len(f.Model) == 0 {
		return nil, errors.New("no model")
	}
	if err := json.Unmarshal(f.Model, &kind); err != nil {
		return nil, err
	}
	if kind.Type == "" && kind.Limit != nil {
		kind.Type = "WordPiece" // older files leave it out
	}
	if kind.Type != "WordPiece" {
		return nil, unsupported("model", kind.Type)
	}
	var model struct {
		Unknown string           `json:"unk_token"`
		Words   map[string]int64 `json:"vocab"`
	}
	if err := json.Unmarshal(f.Model, &model); err != nil {
		return nil, err
	}

	t := &Tokenizer{first: map[string]int64{}, later: map[string]int64{}, names: map[int64]string{}, longest: 100}
	prefix := "##"
	if kind.Prefix != nil {
		prefix = *kind.Prefix
	}
	if prefix == "" {
		return nil, unsupported("prefix", "")
	}
	if kind.Limit != nil {
		t.longest = *kind.Limit
	}
	for name, id := range model.Words {
		if other, ok := t.names[id]; ok || id < 0 {
			return nil, fmt.Errorf("%q has the number %d, like %q", name, id, other)
		}
		t.names[id] = name
		t.first[name] = id
		if rest, ok := strings.CutPrefix(name, prefix); ok && rest != "" {
			t.later[rest] = id
		}
	}
	var ok bool
	if t.unknown, ok = t.first[model.Unknown]; !ok {
		return nil, fmt.Errorf("no number for unknown words, %q", model.Unknown)
	}
	for _, a := range f.Added {
		t.names[a.ID] = a.Content
		if a.Content == "[PAD]" || a.Content == "<pad>" {
			t.filling = a.ID
		}
	}
	if f.Padding != nil {
		t.filling = f.Padding.ID
	}

	if f.Splitter == nil || f.Splitter.Type != "BertPreTokenizer" {
		name := ""
		if f.Splitter != nil {
			name = f.Splitter.Type
		}
		return nil, unsupported("pre_tokenizer", name)
	}
	if n := f.Normalizer; n != nil {
		if n.Type != "BertNormalizer" {
			return nil, unsupported("normalizer", n.Type)
		}
		t.clean, t.chinese, t.lower, t.accents = n.Clean, n.Chinese, n.Lowercase, n.Lowercase
		if n.Accents != nil {
			t.accents = *n.Accents
		}
	}
	return t, t.readMarkers(f.Markers)
}

func unsupported(what, name string) error {
	return fmt.Errorf("%w: %s %q", gonet.ErrUnsupported, what, cmp.Or(name, "none"))
}

// readMarkers reads which markers go around texts and pairs.
func (t *Tokenizer) readMarkers(data []byte) error {
	a, b := piece{text: 0}, piece{text: 1, kind: 1}
	if len(data) == 0 || string(data) == "null" {
		t.single, t.pair = []piece{a}, []piece{a, b}
		return nil
	}
	var kind struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(data, &kind); err != nil {
		return err
	}
	switch kind.Type {
	case "BertProcessing", "RobertaProcessing":
		var ends struct {
			Start marker `json:"cls"`
			End   marker `json:"sep"`
		}
		if err := json.Unmarshal(data, &ends); err != nil {
			return err
		}
		start := piece{text: -1, numbers: []int64{int64(ends.Start)}}
		end := piece{text: -1, numbers: []int64{int64(ends.End)}}
		t.single = []piece{start, a, end}
		if kind.Type == "BertProcessing" {
			t.pair = []piece{start, a, end, b, {text: -1, numbers: end.numbers, kind: 1}}
		} else {
			b.kind = 0
			t.pair = []piece{start, a, end, end, b, end}
		}
		return nil
	case "TemplateProcessing":
		var template struct {
			Single, Pair []templatePiece
			Special      map[string]struct {
				Numbers []int64 `json:"ids"`
			} `json:"special_tokens"`
		}
		if err := json.Unmarshal(data, &template); err != nil {
			return err
		}
		read := func(from []templatePiece, texts int) ([]piece, error) {
			var pieces []piece
			seen := 0
			for _, p := range from {
				switch {
				case p.Marker != nil:
					special, ok := template.Special[p.Marker.ID]
					if !ok {
						return nil, fmt.Errorf("no numbers for the marker %q", p.Marker.ID)
					}
					pieces = append(pieces, piece{text: -1, numbers: special.Numbers, kind: p.Marker.Type})
				case p.Text != nil:
					// Each text must occur once, in order.
					if seen >= texts || p.Text.ID != string(rune('A'+seen)) {
						return nil, fmt.Errorf("text %q in the wrong place", p.Text.ID)
					}
					pieces = append(pieces, piece{text: seen, kind: p.Text.Type})
					seen++
				default:
					return nil, errors.New("a part of the template is empty")
				}
			}
			if seen != texts {
				return nil, fmt.Errorf("a template with %d texts, want %d", seen, texts)
			}
			return pieces, nil
		}
		var err error
		if t.single, err = read(template.Single, 1); err != nil {
			return err
		}
		t.pair, err = read(template.Pair, 2)
		return err
	}
	return unsupported("post_processor", kind.Type)
}

type templatePiece struct {
	Marker *templateItem `json:"SpecialToken"`
	Text   *templateItem `json:"Sequence"`
}

type templateItem struct {
	ID   string `json:"id"`
	Type int64  `json:"type_id"`
}

// marker is the number of a marker, which the file has in a list after the name.
type marker int64

func (m *marker) UnmarshalJSON(data []byte) error {
	var name string
	var id int64
	list := []any{&name, &id}
	if err := json.Unmarshal(data, &list); err != nil {
		return err
	}
	if len(list) != 2 {
		return fmt.Errorf("marker %s", data)
	}
	*m = marker(id)
	return nil
}

// Part returns the word part with the given number, as the model's file has it:
// parts that continue a word usually start with ##. It returns "" for a number
// that the model does not have.
func (t *Tokenizer) Part(id int64) string { return t.names[id] }

// Encode converts texts into one batch. A text with more than limit word parts,
// including the markers around it, is cut, and shorter ones are filled up to the
// longest. Use the limit that the model was trained with. The one in the file is
// often another, so this package ignores it.
//
// Encode returns gonet.ErrShape without texts, and gonet.ErrConfig if the limit
// leaves no room for a text.
func (t *Tokenizer) Encode(limit int, texts ...string) (Batch, error) {
	return t.encode(limit, t.single, len(texts), func(i, _ int) string { return texts[i] })
}

// EncodePairs is Encode for pairs of texts that belong together, such as a
// question and a possible answer. If a pair is too long, the longer text is cut
// first.
func (t *Tokenizer) EncodePairs(limit int, pairs ...[2]string) (Batch, error) {
	return t.encode(limit, t.pair, len(pairs), func(i, j int) string { return pairs[i][j] })
}

func (t *Tokenizer) encode(limit int, pieces []piece, count int, text func(i, j int) string) (Batch, error) {
	if count == 0 {
		return Batch{}, fmt.Errorf("wordpiece: %w: no texts", gonet.ErrShape)
	}
	room, texts := limit, 0
	for _, p := range pieces {
		room -= len(p.numbers)
		if p.text >= 0 {
			texts++
		}
	}
	if room < texts {
		return Batch{}, fmt.Errorf("wordpiece: %w: a limit of %d word parts", gonet.ErrConfig, limit)
	}

	b := Batch{Cut: make([]bool, count)}
	rows := make([][]int64, count)
	kinds := make([][]int64, count)
	longest := 0
	for i := range rows {
		var parts [2][]int64
		if texts == 1 {
			// One more than there is room for shows that the text is too long.
			parts[0] = t.split(text(i, 0), room+1)
			b.Cut[i] = len(parts[0]) > room
			parts[0] = parts[0][:min(len(parts[0]), room)]
		} else {
			parts[0], parts[1] = t.split(text(i, 0), -1), t.split(text(i, 1), -1)
			b.Cut[i] = len(parts[0])+len(parts[1]) > room
			for j, n := range share(len(parts[0]), len(parts[1]), room) {
				parts[j] = parts[j][:n]
			}
		}
		for _, p := range pieces {
			numbers := p.numbers
			if p.text >= 0 {
				numbers = parts[p.text]
			}
			rows[i] = append(rows[i], numbers...)
			for range numbers {
				kinds[i] = append(kinds[i], p.kind)
			}
		}
		longest = max(longest, len(rows[i]))
	}

	b.Shape = []int{count, longest}
	b.IDs, b.Mask, b.Types = make([]int64, count*longest), make([]int64, count*longest), make([]int64, count*longest)
	for i, row := range rows {
		ids, mask := b.IDs[i*longest:][:longest], b.Mask[i*longest:]
		copy(b.Types[i*longest:], kinds[i])
		for j := range copy(ids, row) {
			mask[j] = 1
		}
		for j := len(row); j < longest; j++ {
			ids[j] = t.filling
		}
	}
	return b, nil
}

// share returns how many parts to keep of two texts with a and b parts, so that
// at most room are left. It cuts the longer one until both are equal.
func share(a, b, room int) [2]int {
	if a+b <= room {
		return [2]int{a, b}
	}
	half := room / 2
	switch {
	case a <= half:
		return [2]int{a, room - a}
	case b <= half:
		return [2]int{room - b, b}
	case a > b:
		return [2]int{room - half, half}
	}
	return [2]int{half, room - half}
}
