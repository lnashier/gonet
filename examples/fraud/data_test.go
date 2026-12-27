package main

import (
	"crypto/md5"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// file returns an ARFF file with the given rows, in the dataset's layout.
func file(rows ...string) string {
	var b strings.Builder
	b.WriteString("% A comment\n@relation creditcard\n\n@attribute Time real\n")
	for i := range anonymized {
		fmt.Fprintf(&b, "@ATTRIBUTE 'V%d' REAL\n", i+1)
	}
	b.WriteString("@attribute Amount real\n@attribute Class {'0','1'}\n\n@data\n")
	return b.String() + strings.Join(rows, "\n") + "\n"
}

// row returns a row in which V1 is v and V28 is -v.
func row(time, v, amount float64, class string) string {
	return fmt.Sprintf("%v,%v%s,%v,%v,%s", time, v, strings.Repeat(",0", anonymized-2), -v, amount, class)
}

func TestReadARFF(t *testing.T) {
	got, err := readARFF(strings.NewReader(file(row(0, 1.5, 9.99, "'0'"), "", row(7, 1e-3, 0, "'1'"), row(8, 2, 3, "1"))))
	if err != nil {
		t.Fatal(err)
	}
	want := []transaction{{time: 0, amount: 9.99}, {time: 7, fraud: true}, {time: 8, amount: 3, fraud: true}}
	for i, v := range []float64{1.5, 1e-3, 2} {
		want[i].v[0], want[i].v[27] = v, -v
	}
	if len(got) != 3 || got[0] != want[0] || got[1] != want[1] || got[2] != want[2] {
		t.Errorf("got %v, want %v", got, want)
	}

	input := got[0].input()
	if len(input) != inputs || input[0] != math.Log1p(9.99) || input[1] != 1.5 || input[28] != -1.5 {
		t.Errorf("input = %v, want the logarithm of the amount, then V1 to V28", input)
	}
}

func TestReadARFFRejectsInvalidFiles(t *testing.T) {
	good := row(0, 1, 2, "'0'")
	for name, content := range map[string]string{
		"empty":           "",
		"no rows":         file(),
		"missing column":  strings.Replace(file(good), "@attribute Amount real\n", "", 1),
		"short attribute": strings.Replace(file(good), "Amount real", "Amount", 1),
		"short row":       file(good, "1,2,3"),
		"not a number":    file(row(0, 1, 2, "'0'"), strings.Replace(good, "1", "x", 1)),
		"negative amount": file(row(0, 1, -2, "'0'")),
		"unknown class":   file(row(0, 1, 2, "'2'")),
	} {
		if got, err := readARFF(strings.NewReader(content)); err == nil {
			t.Errorf("%s: got %v, want an error", name, got)
		}
	}
}

func TestReadFileChecksMD5(t *testing.T) {
	content := file(row(0, 1, 2, "'0'"))
	name := filepath.Join(t.TempDir(), "data.arff")
	if err := os.WriteFile(name, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := md5.Sum([]byte(content))
	if got, err := readFile(name, hex.EncodeToString(sum[:])); err != nil || len(got) != 1 {
		t.Errorf("readFile = %v, %v, want one transaction", got, err)
	}
	if _, err := readFile(name, datasetMD5); err == nil {
		t.Error("a file with another MD5 was accepted")
	}
}

func TestRemoveDuplicates(t *testing.T) {
	a, b := transaction{time: 1}, transaction{time: 2}
	aFraud := transaction{time: 1, fraud: true}
	got := removeDuplicates([]transaction{b, a, b, aFraud, a})
	if len(got) != 3 || got[0] != b || got[1] != a || got[2] != aFraud {
		t.Errorf("got %v, want the first of each, in order", got)
	}
}

func TestSplitByTime(t *testing.T) {
	var all []transaction
	for i := range 10 {
		all = append(all, transaction{time: float64(i * 7 % 10)}) // 0, 7, 4, 1, ...
	}
	s := splitByTime(all)
	if len(s.training) != 6 || len(s.validation) != 2 || len(s.test) != 2 {
		t.Fatalf("got %d, %d and %d, want 6, 2 and 2", len(s.training), len(s.validation), len(s.test))
	}
	i := 0
	for _, part := range [][]transaction{s.training, s.validation, s.test} {
		for _, tr := range part {
			if tr.time != float64(i) {
				t.Errorf("position %d has time %v", i, tr.time)
			}
			i++
		}
	}
	if all[1].time != 7 {
		t.Error("splitByTime reordered its input")
	}
}
