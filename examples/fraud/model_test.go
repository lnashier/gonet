package main

import (
	"errors"
	"io/fs"
	"math/rand/v2"
	"testing"

	"github.com/lnashier/gonet"
)

// TestTrainAndTest runs both commands on made-up transactions, in which frauds
// have a high V1.
func TestTrainAndTest(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	var all []transaction
	for i := range 2000 {
		tr := transaction{time: float64(i), amount: 100 * rng.Float64(), fraud: i%20 == 0}
		for j := range tr.v {
			tr.v[j] = rng.NormFloat64()
		}
		if tr.fraud {
			tr.v[0] += 8
		}
		all = append(all, tr)
	}
	s, folder := splitByTime(all), t.TempDir()
	if err := train(t.Context(), s, folder, 2); err != nil {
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
	if got := averagePrecision(scores, labels(s.test)); got < 0.95 {
		t.Errorf("average precision = %v, want at least 0.95", got)
	}
}

func TestRunRejectsInvalidCommands(t *testing.T) {
	for _, args := range [][]string{
		nil, {"dance"}, {"train", "-seeds", "0"}, {"train", "-data", "missing.arff"}, {"test", "-unknown"},
	} {
		if err := run(t.Context(), args); err == nil {
			t.Errorf("run(%q) succeeded, want an error", args)
		}
	}
}
