package main

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

func TestWordPiece(t *testing.T) {
	list := "[PAD] [UNK] [CLS] [SEP] can ' t log ##in ##s in ! creme 你 你好"
	w := &wordPiece{numbers: map[string]int64{}, unknown: 1, first: 2, after: 3}
	names := strings.Fields(list)
	for i, name := range names {
		w.numbers[name] = int64(i)
	}
	for text, want := range map[string]string{
		"I can't LOGIN!":                "[CLS] [UNK] can ' t log ##in ! [SEP]",
		"logins":                        "[CLS] log ##in ##s [SEP]",
		"login2":                        "[CLS] [UNK] [SEP]",
		" \tCrème\u200b":                "[CLS] creme [SEP]",
		"你好":                            "[CLS] 你 [UNK] [SEP]",
		"":                              "[CLS] [SEP]",
		"in in in in in in in in in in": "[CLS] in in in in in in in in [SEP]",
		strings.Repeat("in", 60):        "[CLS] [UNK] [SEP]",
	} {
		var got []string
		for _, id := range w.split(text, 10) {
			got = append(got, names[id])
		}
		if !reflect.DeepEqual(got, strings.Fields(want)) {
			t.Errorf("%q: got %v, want %s", text, got, want)
		}
	}
}

func TestDifference(t *testing.T) {
	want := []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0x40} // 1 and 2
	if d, err := difference([]float32{1, 1.5}, want); err != nil || d != 0.25 {
		t.Errorf("got %v, %v, want 0.25", d, err)
	}
	nan := []float32{1, 0}
	nan[1] /= nan[1]
	for _, got := range [][]float32{{1}, nan} {
		if _, err := difference(got, want); err == nil {
			t.Errorf("no error for %v", got)
		}
	}
	if _, err := difference([]float32{0}, slices.Repeat([]byte{0}, 4)); err == nil {
		t.Error("no error for a result of zeros")
	}
}
