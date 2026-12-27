package main

import (
	"errors"
	"io/fs"
	"math/rand/v2"
	"testing"

	"github.com/lnashier/gonet"
)

// madeUp returns made-up transactions, in which frauds have a high V1.
func madeUp() splits {
	rng := rand.New(rand.NewPCG(1, 1))
	var all []transaction
	for i := range 1000 {
		tr := transaction{time: float64(i), amount: 100 * rng.Float64(), fraud: i%20 == 0}
		for j := range tr.v {
			tr.v[j] = rng.NormFloat64()
		}
		if tr.fraud {
			tr.v[0] += 8
		}
		all = append(all, tr)
	}
	return splitByTime(all)
}

func TestTrainAndTest(t *testing.T) {
	s, folder := madeUp(), t.TempDir()
	if err := train(t.Context(), s, folder, 2, 0.1); err != nil {
		t.Fatal(err)
	}
	if err := test(s, folder, 2); err != nil {
		t.Fatal(err)
	}
	if err := test(s, folder, 3); !errors.Is(err, fs.ErrNotExist) {
		t.Error("testing a model that was not trained gave another error than a missing file")
	}

	nn, err := gonet.LoadFile(modelName(folder, 1))
	if err != nil {
		t.Fatal(err)
	}
	scores, err := score(nn, dataset(s.test).Inputs)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := gonet.AveragePrecision(labels(s.test), scores); err != nil || got < 0.95 {
		t.Errorf("average precision = %v, %v, want at least 0.95", got, err)
	}
}

func TestRunRejectsInvalidCommands(t *testing.T) {
	for _, args := range [][]string{
		nil, {"dance"}, {"train", "-seeds", "0"}, {"train", "-data", "missing.arff"}, {"test", "-unknown"},
		{"serve", "-model", "missing.json", "-address", "localhost:0"}, {"serve", "-address", "nowhere"},
	} {
		if err := run(t.Context(), args); err == nil {
			t.Errorf("run(%q) succeeded, want an error", args)
		}
	}
}
