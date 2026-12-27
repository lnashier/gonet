package help

import (
	"context"
	"errors"
	"path/filepath"
	"testing"
	"time"

	"github.com/lnashier/gonet/feedforward"
	"github.com/lnashier/gonet/fns"
)

var (
	inputs  = [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	targets = [][]float64{{0}, {1}, {1}, {0}}
)

func newNetwork() *feedforward.Network {
	return feedforward.New(
		feedforward.Shapes([]int{2, 4, 1}),
		feedforward.Activation(fns.Sigmoid),
		feedforward.ActivationDerivative(fns.SigmoidDerivative),
	)
}

func TestTrainFewEpochs(t *testing.T) {
	for _, epochs := range []int{0, 1, 5} {
		if err := Train(context.Background(), newNetwork(), epochs, inputs, targets); err != nil {
			t.Errorf("%d epochs: %v", epochs, err)
		}
	}
}

// Run with -race: stats are read by the progress printer while training.
func TestTrainReportsProgressConcurrently(t *testing.T) {
	err := Train(context.Background(), newNetwork(), 20000, inputs, targets, EchoStatsEvery(time.Millisecond))
	if err != nil {
		t.Error(err)
	}
}

func TestTrainCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	nn := newNetwork()
	// The loss is first computed after epoch 0.
	err := Train(ctx, nn, 100, inputs, targets, LossFunc(func(_, _ [][]float64) float64 {
		cancel()
		return 0
	}))
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
	if nn.EpochStats(1).Inputs != 0 {
		t.Error("training went on after cancel")
	}
	if err := Train(ctx, newNetwork(), 1, inputs, targets); !errors.Is(err, context.Canceled) {
		t.Errorf("already cancelled: err = %v, want context.Canceled", err)
	}
}

func TestSaveLoad(t *testing.T) {
	nn := newNetwork()
	name := filepath.Join(t.TempDir(), "new", "dir", "model")
	if err := Save(name, nn); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadFeedforward(name, feedforward.Activation(fns.Sigmoid))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := loaded.Predict(inputs[1])[0], nn.Predict(inputs[1])[0]; got != want {
		t.Errorf("Predict = %v, want %v", got, want)
	}
	// The parent of this path is a file, not a directory.
	if err := Save(filepath.Join(name, "model"), nn); err == nil {
		t.Error("Save below a file succeeded, want an error")
	}
}
