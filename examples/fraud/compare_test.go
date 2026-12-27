package main

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/lnashier/gonet"
)

func TestCountedAveragePrecision(t *testing.T) {
	// Counts must have the same effect as repeating the transactions.
	scores, frauds := []float64{0.9, 0.7, 0.7, 0.4, 0.2}, []bool{true, false, true, true, false}
	counts := []int{2, 3, 1, 0, 4}
	var repeatedScores []float64
	var repeatedFrauds []bool
	for i, n := range counts {
		for range n {
			repeatedScores = append(repeatedScores, scores[i])
			repeatedFrauds = append(repeatedFrauds, frauds[i])
		}
	}
	got := countedAveragePrecision(scores, frauds, byScore(scores), counts)
	if want, err := gonet.AveragePrecision(repeatedFrauds, repeatedScores); err != nil || math.Abs(got-want) > 1e-12 {
		t.Errorf("got %v, want %v, %v", got, want, err)
	}
	if got := countedAveragePrecision(scores, frauds, byScore(scores), []int{0, 1, 0, 0, 1}); got != 0 {
		t.Errorf("without frauds: got %v, want 0", got)
	}
	// The highest score may be left out completely.
	if got := countedAveragePrecision(scores, frauds, byScore(scores), []int{0, 0, 0, 1, 1}); got != 1 {
		t.Errorf("got %v, want 1", got)
	}
}

func TestDifferenceInterval(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	frauds := make([]bool, 2000)
	for i := range frauds {
		frauds[i] = i%20 == 0
	}
	// runs returns scores in which frauds are higher by gap, plus noise.
	runs := func(gap float64) [][]float64 {
		all := make([][]float64, 3)
		for r := range all {
			for _, fraud := range frauds {
				s := rng.NormFloat64()
				if fraud {
					s += gap
				}
				all[r] = append(all[r], s)
			}
		}
		return all
	}
	good, similar, bad := runs(3), runs(3), runs(1)
	if low, high := differenceInterval(good, similar, frauds, 400); low > 0 || high < 0 || low >= high {
		t.Errorf("similar models: %v to %v, want an interval around 0", low, high)
	}
	if low, _ := differenceInterval(good, bad, frauds, 400); low <= 0 {
		t.Errorf("good against bad: interval starts at %v, want above 0", low)
	}
}

func TestExport(t *testing.T) {
	folder := filepath.Join(t.TempDir(), "new")
	fraud, normal := transaction{amount: 5, fraud: true}, transaction{time: 1, amount: 7}
	fraud.v[27] = 0.1
	if err := export(splits{[]transaction{fraud, normal}, []transaction{normal}, nil}, folder); err != nil {
		t.Fatal(err)
	}
	got, err := readNumbers(filepath.Join(folder, "training.f64"))
	if err != nil {
		t.Fatal(err)
	}
	want := slices.Concat(fraud.input(), []float64{1}, normal.input(), []float64{0})
	if !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestCompareNeedsScores(t *testing.T) {
	data, folder := madeUp(), t.TempDir()
	if err := train(t.Context(), data, folder, 1, 0); err != nil {
		t.Fatal(err)
	}
	if err := compare(data, folder, 1); err == nil {
		t.Error("compare without scores succeeded")
	}
	scores := make([]float64, len(data.test))
	for _, name := range []string{"network-01", "logistic-01", "boosting-01"} {
		if err := writeNumbers(filepath.Join(folder, "scores-"+name+".f64"), scores); err != nil {
			t.Fatal(err)
		}
	}
	if err := compare(data, folder, 1); err != nil {
		t.Error(err)
	}
	if err := writeNumbers(filepath.Join(folder, "scores-network-01.f64"), scores[1:]); err != nil {
		t.Fatal(err)
	}
	if err := compare(data, folder, 1); err == nil {
		t.Error("compare with a missing score succeeded")
	}
}
