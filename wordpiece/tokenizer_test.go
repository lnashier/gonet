package wordpiece

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"unicode/utf8"

	"github.com/lnashier/gonet"
)

const vocabulary = "[PAD] [UNK] [CLS] [SEP] the parcel par ##cel ##s is late where ? ' t can ! creme strasse straße 你 好 " +
	"\u1112 ##\u1161 ##\u11ab i ##\u0307 É cole ##cole e [ sep ] a ##a ##b"

const bertMarkers = `{"type": "TemplateProcessing",
	"single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
	"pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
		{"Sequence": {"id": "B", "type_id": 1}}, {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
	"special_tokens": {"[CLS]": {"ids": [2]}, "[SEP]": {"ids": [3]}}}`

// tokenizerFile returns a file with a small vocabulary. Each change replaces a
// part of it.
func tokenizerFile(t testing.TB, changes ...string) string {
	t.Helper()
	words := map[string]int{}
	for i, w := range strings.Fields(vocabulary) {
		words[w] = i
	}
	list, err := json.Marshal(words)
	if err != nil {
		t.Fatal(err)
	}
	file := `{"added_tokens": [{"id": 0, "content": "[PAD]"}], "padding": null,
		"normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
		"pre_tokenizer": {"type": "BertPreTokenizer"}, "post_processor": ` + bertMarkers + `,
		"model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 10, "vocab": ` + string(list) + `}}`
	for i := 0; i < len(changes); i += 2 {
		if !strings.Contains(file, changes[i]) {
			t.Fatalf("the file does not contain %s", changes[i])
		}
		file = strings.Replace(file, changes[i], changes[i+1], 1)
	}
	return file
}

func mustLoad(t testing.TB, changes ...string) *Tokenizer {
	t.Helper()
	w, err := Load(strings.NewReader(tokenizerFile(t, changes...)))
	if err != nil {
		t.Fatal(err)
	}
	return w
}

func (t *Tokenizer) text(ids []int64) string {
	var parts []string
	for _, id := range ids {
		parts = append(parts, t.Part(id))
	}
	return strings.Join(parts, " ")
}

func TestEncode(t *testing.T) {
	lower := mustLoad(t)
	exact := mustLoad(t, `"lowercase": true`, `"lowercase": false`)
	accents := mustLoad(t, `"strip_accents": null`, `"strip_accents": false`)
	for _, c := range []struct {
		tokenizer  *Tokenizer
		text, want string
	}{
		{lower, "The parcels", "the parcel ##s"}, // the longest part first
		{lower, "Where is the PARCEL?", "where is the parcel ?"},
		{lower, "can't!!", "can ' t ! !"},
		{lower, "parcelx late", "[UNK] late"},
		{lower, " \t\n is\u00a0late\u2003", "is late"},
		{lower, "", ""},
		{lower, "pa\x00rc\u200be\u00adl\ufffd", "parcel"},
		{lower, "par\xffcel", "parcel"},
		{lower, "aaaaaaaaaa", "a" + strings.Repeat(" ##a", 9)},
		{lower, "aaaaaaaaaaa", "[UNK]"}, // more letters than a word may have
		{lower, "Crème cre\u0300me", "creme creme"},
		{lower, "École", "e ##cole"},
		{exact, "École THE", "É ##cole [UNK]"},
		{lower, "你好the好", "你 好 the 好"},
		{lower, "\u1112\u1161\u11ab 한", "\u1112 ##\u1161 ##\u11ab \u1112 ##\u1161 ##\u11ab"},
		{lower, "İ", "i"},
		{accents, "İ", "i ##\u0307"},
		{accents, "STRASSE Straße", "strasse straße"},
		{lower, "is [SEP] late", "is [ sep ] late"}, // not a marker
	} {
		b, err := c.tokenizer.Encode(100, c.text)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := c.tokenizer.text(b.IDs), strings.Join(strings.Fields("[CLS] "+c.want+" [SEP]"), " "); got != want {
			t.Errorf("%q: got %s, want %s", c.text, got, want)
		}
		if b.Cut[0] {
			t.Errorf("%q was cut", c.text)
		}
	}
}

func TestBatch(t *testing.T) {
	w := mustLoad(t)
	got, err := w.Encode(5, "the parcels is late", "late", "is the late")
	if err != nil {
		t.Fatal(err)
	}
	want := Batch{
		IDs:   []int64{2, 4, 5, 8, 3, 2, 10, 3, 0, 0, 2, 9, 4, 10, 3},
		Mask:  []int64{1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1},
		Types: make([]int64, 15),
		Shape: []int{3, 5},
		Cut:   []bool{true, false, false},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got  %v\nwant %v", got, want)
	}

	filled := mustLoad(t, `"padding": null`, `"padding": {"pad_id": 7}`)
	if got, err = filled.Encode(5, "", "late"); err != nil || !slices.Equal(got.IDs, []int64{2, 3, 7, 2, 10, 3}) {
		t.Errorf("got %v, %v", got.IDs, err)
	}
	for _, limit := range []int{-1, 0, 2} {
		if _, err := w.Encode(limit, "late"); !errors.Is(err, gonet.ErrConfig) {
			t.Errorf("limit %d: got %v, want ErrConfig", limit, err)
		}
	}
	if _, err := w.EncodePairs(4, [2]string{"a", "a"}); !errors.Is(err, gonet.ErrConfig) {
		t.Errorf("got %v, want ErrConfig", err)
	}
	if _, err := w.Encode(5); !errors.Is(err, gonet.ErrShape) {
		t.Errorf("got %v, want ErrShape", err)
	}
	if w.Part(-1) != "" || w.Part(4) != "the" {
		t.Error("Part is wrong")
	}
}

func TestPairs(t *testing.T) {
	bert := mustLoad(t)
	old := mustLoad(t, bertMarkers, `{"type": "BertProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]}`)
	roberta := mustLoad(t, bertMarkers, `{"type": "RobertaProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]}`)
	none := mustLoad(t, bertMarkers, `null`)
	for _, c := range []struct {
		tokenizer *Tokenizer
		limit     int
		a, b      string
		want      string
		types     []int64
	}{
		{bert, 9, "the parcel", "is late", "[CLS] the parcel [SEP] is late [SEP]", []int64{0, 0, 0, 0, 1, 1, 1}},
		{old, 9, "the parcel", "is late", "[CLS] the parcel [SEP] is late [SEP]", []int64{0, 0, 0, 0, 1, 1, 1}},
		{roberta, 9, "the parcel", "is late", "[CLS] the parcel [SEP] [SEP] is late [SEP]", make([]int64, 8)},
		{none, 9, "the parcel", "is late", "the parcel is late", []int64{0, 0, 1, 1}},
		{bert, 7, "the", "is late late late", "[CLS] the [SEP] is late late [SEP]", []int64{0, 0, 0, 1, 1, 1, 1}},
		{bert, 8, "a a a a", "is late late late", "[CLS] a a [SEP] is late late [SEP]", []int64{0, 0, 0, 0, 1, 1, 1, 1}},
		{bert, 8, "a a a a a", "is late late late", "[CLS] a a a [SEP] is late [SEP]", []int64{0, 0, 0, 0, 0, 1, 1, 1}},
	} {
		b, err := c.tokenizer.EncodePairs(c.limit, [2]string{c.a, c.b})
		if err != nil {
			t.Fatal(err)
		}
		if got := c.tokenizer.text(b.IDs); got != c.want || !slices.Equal(b.Types, c.types) {
			t.Errorf("got %s %v, want %s %v", got, b.Types, c.want, c.types)
		}
		if long := len(strings.Fields(c.a+" "+c.b)) > c.limit-3; b.Cut[0] != long && c.tokenizer == bert {
			t.Errorf("%s: Cut is %v", c.want, b.Cut[0])
		}
	}
}

func TestLoad(t *testing.T) {
	mustLoad(t, `"type": "WordPiece", `, ``) // as in older files
	for name, c := range map[string]struct {
		change []string
		want   error
	}{
		"other model":           {[]string{`"type": "WordPiece"`, `"type": "BPE"`}, gonet.ErrUnsupported},
		"other normalizer":      {[]string{`BertNormalizer`, `NFC`}, gonet.ErrUnsupported},
		"other splitter":        {[]string{`BertPreTokenizer`, `ByteLevel`}, gonet.ErrUnsupported},
		"no splitter":           {[]string{`{"type": "BertPreTokenizer"}`, `null`}, gonet.ErrUnsupported},
		"other markers":         {[]string{`TemplateProcessing`, `Sequence`}, gonet.ErrUnsupported},
		"no unknown word":       {[]string{`"unk_token": "[UNK]"`, `"unk_token": "?!"`}, gonet.ErrModel},
		"number used twice":     {[]string{`"late":10`, `"late":9`}, gonet.ErrModel},
		"negative number":       {[]string{`"late":10`, `"late":-10`}, gonet.ErrModel},
		"unknown marker":        {[]string{`"[SEP]": {"ids": [3]}`, `"x": {"ids": [3]}`}, gonet.ErrModel},
		"text missing in pairs": {[]string{`{"Sequence": {"id": "B", "type_id": 1}},`, ``}, gonet.ErrModel},
		"texts swapped":         {[]string{`{"id": "B"`, `{"id": "A"`}, gonet.ErrModel},
		"no model":              {[]string{`"model"`, `"other"`}, gonet.ErrModel},
		"damaged":               {[]string{`"padding"`, `padding`}, gonet.ErrModel},
		"wrong marker":          {[]string{bertMarkers, `{"type": "BertProcessing", "sep": ["[SEP]"], "cls": [1, 2, 3]}`}, gonet.ErrModel},
	} {
		if _, err := Load(strings.NewReader(tokenizerFile(t, c.change...))); !errors.Is(err, c.want) {
			t.Errorf("%s: got %v, want %v", name, err, c.want)
		}
	}
	unigram := `{"model": {"type": "Unigram", "vocab": [["a", -1.5]]}}`
	if _, err := Load(strings.NewReader(unigram)); !errors.Is(err, gonet.ErrUnsupported) || !strings.Contains(err.Error(), "Unigram") {
		t.Errorf("got %v, want ErrUnsupported with the name", err)
	}
	if _, err := Load(iotest.ErrReader(errors.ErrUnsupported)); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("got %v, want the error of the reader", err)
	}
	if _, err := LoadFile(filepath.Join(t.TempDir(), "missing.json")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("got %v, want ErrNotExist", err)
	}
}

func TestAccents(t *testing.T) {
	for r, plain := range withoutAccents() {
		if r < 0x80 || plain == "" || !utf8.ValidString(plain) || plain == string(r) {
			t.Errorf("%q becomes %q", r, plain)
		}
	}
	if n := len(withoutAccents()); n < 2000 {
		t.Errorf("%d characters, want about 2,040", n)
	}
}

func TestConcurrent(t *testing.T) {
	w := mustLoad(t)
	var wait sync.WaitGroup
	for range 8 {
		wait.Go(func() {
			for range 50 {
				if b, err := w.Encode(9, "Crème 你 parcels"); err != nil || w.text(b.IDs) != "[CLS] creme 你 parcel ##s [SEP]" {
					t.Errorf("got %s, %v", w.text(b.IDs), err)
				}
			}
		})
	}
	wait.Wait()
}

func FuzzEncode(f *testing.F) {
	w := mustLoad(f)
	f.Add("The parcels", "İ 你好 한 é\xff", 7)
	f.Fuzz(func(t *testing.T, a, b string, limit int) {
		limit = 5 + (limit&0x7fffffff)%50
		one, err := w.Encode(limit, a, b)
		if err != nil {
			t.Fatal(err)
		}
		pair, err := w.EncodePairs(limit, [2]string{a, b})
		if err != nil {
			t.Fatal(err)
		}
		for _, batch := range []Batch{one, pair} {
			size := batch.Shape[0] * batch.Shape[1]
			if batch.Shape[1] > limit || len(batch.IDs) != size || len(batch.Mask) != size || len(batch.Types) != size {
				t.Fatalf("shape %v with %d values, limit %d", batch.Shape, len(batch.IDs), limit)
			}
			for i, id := range batch.IDs {
				if w.Part(id) == "" || i%batch.Shape[1] == 0 && id != 2 {
					t.Fatalf("part %d is %d", i, id)
				}
			}
		}
		// The limit must not change what comes before it.
		all, err := w.Encode(1<<20, a)
		if err != nil {
			t.Fatal(err)
		}
		n := min(len(all.IDs), limit) - 1
		if !slices.Equal(one.IDs[:n], all.IDs[:n]) || one.Cut[0] != (len(all.IDs) > limit) {
			t.Fatalf("got %v, want the start of %v", one.IDs, all.IDs)
		}
	})
}

func FuzzLoad(f *testing.F) {
	f.Add([]byte(tokenizerFile(f)))
	f.Add([]byte(tokenizerFile(f, bertMarkers, `{"type": "RobertaProcessing", "sep": ["[SEP]", 3], "cls": ["[CLS]", 2]}`)))
	f.Fuzz(func(t *testing.T, data []byte) {
		if w, err := Load(bytes.NewReader(data)); err == nil {
			w.Encode(9, "The parcels", "é 你")
			w.EncodePairs(9, [2]string{"The", "parcels"})
		}
	})
}

func BenchmarkEncode(b *testing.B) {
	w := mustLoad(b)
	for name, text := range map[string]string{"question": "Where is the parcel? Can't the parcels!", "accents": "crème Crème CRÈME crème Crème", "long": strings.Repeat("the parcels ", 5000)} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := w.Encode(256, text); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
