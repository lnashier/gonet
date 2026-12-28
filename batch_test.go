package gonet

import (
	"math/rand/v2"
	"reflect"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/lnashier/gonet/internal/cpu"
)

func TestParallel(t *testing.T) {
	for _, n := range []int{0, 1, 2, 7, 1000} {
		for _, work := range []int{0, 2 * minWork, 100 * minWork} {
			var mu sync.Mutex
			calls := make([]int, n)
			cpu.Parallel(cores(n, work), n, func(from, to int) {
				mu.Lock()
				defer mu.Unlock()
				for i := from; i < to; i++ {
					calls[i]++
				}
			})
			for i, c := range calls {
				if c != 1 {
					t.Errorf("n %d, work %d: item %d was done %d times", n, work, i, c)
				}
			}
		}
	}
}

// The number of cores must not change any result, not even by rounding.
func TestCoresDoNotChangeResults(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	random := func(n int) Dataset {
		var data Dataset
		for range n {
			input := make([]float64, 30)
			for i := range input {
				input[i] = rng.NormFloat64()
			}
			data.Inputs = append(data.Inputs, input)
			data.Targets = append(data.Targets, OneHot(rng.IntN(3), 3))
		}
		return data
	}
	data, validation := random(520), random(300)
	scaling := standardize(t, data.Inputs)

	run := func(cores int) (*Network, []Epoch, [][]float64) {
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(cores))
		nn := mustNew(t, Config{Inputs: 30, Scaling: scaling, Layers: []Layer{{130, ReLU}, {100, Tanh}, {3, Softmax}}, Seed: 1})
		var epochs []Epoch
		// A batch of 520 takes three blocks.
		fit(t, nn, data, TrainConfig{Loss: CrossEntropy, Optimizer: Adam{}, Epochs: 2, BatchSize: 520, Seed: 1,
			Validation: &validation, OnEpoch: func(e Epoch) {
				e.Duration = 0
				epochs = append(epochs, e)
			}})
		outputs, err := nn.PredictBatch(validation.Inputs)
		if err != nil {
			t.Fatal(err)
		}
		return nn, epochs, outputs
	}
	oneNet, oneEpochs, oneOutputs := run(1)
	net, epochs, outputs := run(7)
	if !reflect.DeepEqual(net, oneNet) || !reflect.DeepEqual(epochs, oneEpochs) || !reflect.DeepEqual(outputs, oneOutputs) {
		t.Error("results on 7 cores differ from those on 1")
	}
	for i, input := range validation.Inputs {
		if !reflect.DeepEqual(outputs[i], mustPredict(t, oneNet, input...)) {
			t.Fatal("PredictBatch differs from Predict")
		}
	}
}

func TestCoresDoNotChangeOptimizers(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	start, grads := make([]float64, 5*minWork), make([]float64, 5*minWork)
	for i := range start {
		start[i], grads[i] = rng.NormFloat64(), rng.NormFloat64()
	}
	for name, optimizer := range map[string]Optimizer{
		"sgd":      SGD{LearningRate: 0.1},
		"momentum": SGD{LearningRate: 0.1, Momentum: 0.9},
		"adam":     Adam{},
	} {
		run := func(cores int) []float64 {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(cores))
			params := slices.Clone(start)
			step := optimizer.start([][]float64{params, {0}})
			for range 3 {
				step([][]float64{grads, {0}})
			}
			return params
		}
		if !slices.Equal(run(7), run(1)) {
			t.Errorf("%s: results on 7 cores differ from those on 1", name)
		}
	}
}
