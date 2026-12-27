package gonet

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
)

// pulled returns a network that is a single bias, starting at 0, and a config
// that pulls it towards 1 by a tenth of the distance per epoch. Validation has
// the given target, so its loss is lowest when the bias is near that.
func pulled(validationTarget float64) (*Network, Dataset, TrainConfig) {
	nn := identity(1, Linear)
	nn.layers[0].weights[0] = 0
	data := Dataset{Inputs: [][]float64{{0}}, Targets: [][]float64{{1}}}
	return nn, data, TrainConfig{
		Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 0.05}, Epochs: 50,
		Validation: &Dataset{Inputs: [][]float64{{0}}, Targets: [][]float64{{validationTarget}}},
	}
}

// biasAfter is the bias of a pulled network after n epochs.
func biasAfter(n int) float64 { return 1 - math.Pow(0.9, float64(n)) }

func checkBias(t *testing.T, nn *Network, epochs int) {
	t.Helper()
	if got, want := nn.layers[0].biases[0], biasAfter(epochs); math.Abs(got-want) > 1e-12 {
		t.Errorf("bias = %v, want %v from epoch %d", got, want, epochs)
	}
}

func TestValidationKeepsBestEpoch(t *testing.T) {
	nn, data, cfg := pulled(biasAfter(5))
	var losses []float64
	cfg.OnEpoch = func(e Epoch) { losses = append(losses, e.ValidationLoss) }
	result := fit(t, nn, data, cfg)
	if result.Epochs != 50 || result.BestEpoch != 5 || result.StoppedEarly {
		t.Errorf("result = %+v, want all 50 epochs with epoch 5 the best", result)
	}
	checkBias(t, nn, 5)
	for i, got := range losses {
		d := biasAfter(i+1) - biasAfter(5)
		if math.Abs(got-d*d) > 1e-12 {
			t.Errorf("epoch %d: ValidationLoss = %v, want %v", i+1, got, d*d)
		}
	}
}

func TestPatience(t *testing.T) {
	nn, data, cfg := pulled(biasAfter(5))
	cfg.Patience = 3
	if result := fit(t, nn, data, cfg); result.Epochs != 8 || result.BestEpoch != 5 || !result.StoppedEarly {
		t.Errorf("result = %+v, want a stop at epoch 8 with epoch 5 the best", result)
	}
	checkBias(t, nn, 5)

	// Patience does not run out while the loss keeps falling.
	nn, data, cfg = pulled(1)
	cfg.Patience = 1
	if result := fit(t, nn, data, cfg); result.Epochs != 50 || result.BestEpoch != 50 || result.StoppedEarly {
		t.Errorf("result = %+v, want all 50 epochs", result)
	}
	checkBias(t, nn, 50)
}

func TestPatienceStopsWhenLossStaysEqual(t *testing.T) {
	// With a zero input and a ReLU that is off, nothing ever changes.
	nn := identity(1, ReLU)
	nn.layers[0].biases[0] = -1
	data := Dataset{Inputs: [][]float64{{0}}, Targets: [][]float64{{1}}}
	result := fit(t, nn, data, TrainConfig{
		Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 0.1}, Epochs: 50, Validation: &data, Patience: 2,
	})
	if result.Epochs != 3 || result.BestEpoch != 1 || !result.StoppedEarly {
		t.Errorf("result = %+v, want a stop at epoch 3 with epoch 1 the best", result)
	}
}

func TestValidationLossWithoutData(t *testing.T) {
	nn, data, cfg := pulled(1)
	cfg.Validation = nil
	cfg.OnEpoch = func(e Epoch) {
		if !math.IsNaN(e.ValidationLoss) {
			t.Errorf("ValidationLoss = %v, want NaN", e.ValidationLoss)
		}
	}
	fit(t, nn, data, cfg)
	checkBias(t, nn, 50)
}

func TestCancelKeepsBestEpoch(t *testing.T) {
	nn, data, cfg := pulled(biasAfter(5))
	ctx, cancel := context.WithCancel(t.Context())
	cfg.OnEpoch = func(e Epoch) {
		if e.Number == 9 {
			cancel()
		}
	}
	result, err := nn.Fit(ctx, data, cfg)
	if !errors.Is(err, context.Canceled) || result.Epochs != 9 || result.BestEpoch != 5 {
		t.Errorf("Fit = %+v, %v, want 9 epochs with epoch 5 the best, and context.Canceled", result, err)
	}
	checkBias(t, nn, 5)
}

func TestDivergingRestoresWeightsFromBeforeFit(t *testing.T) {
	data := Dataset{Inputs: [][]float64{{10}, {-10}}, Targets: [][]float64{{1}, {0}}}
	huge := Dataset{Inputs: [][]float64{{1e200}}, Targets: [][]float64{{0}}}
	for name, validation := range map[string]*Dataset{"after a best epoch": &data, "on validation data only": &huge} {
		t.Run(name, func(t *testing.T) {
			nn := mustNew(t, Config{Inputs: 1, Layers: []Layer{{1, Linear}}, Seed: 1})
			start := slices.Concat(nn.params()...)
			result, err := nn.Fit(t.Context(), data, TrainConfig{
				Loss: MeanSquaredError, Optimizer: SGD{LearningRate: 100}, Epochs: 1000, Validation: validation,
			})
			if !errors.Is(err, ErrDiverged) || result.BestEpoch != 0 {
				t.Fatalf("Fit = %+v, %v, want ErrDiverged and no best epoch", result, err)
			}
			if !slices.Equal(slices.Concat(nn.params()...), start) {
				t.Error("the weights from before Fit were not restored")
			}
		})
	}
}

func TestInvalidValidationData(t *testing.T) {
	nn, data, cfg := pulled(1)
	for name, validation := range map[string]Dataset{
		"empty":       {},
		"wrong shape": {Inputs: [][]float64{{1, 2}}, Targets: [][]float64{{1}}},
	} {
		cfg.Validation = &validation
		if _, err := nn.Fit(t.Context(), data, cfg); !errors.Is(err, ErrShape) {
			t.Errorf("%s: err = %v, want ErrShape", name, err)
		}
	}
	checkBias(t, nn, 0)
}
