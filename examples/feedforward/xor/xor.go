package xor

import (
	"context"
	"fmt"

	"feedforward/example"

	"github.com/lnashier/gonet"
)

const model = "bin/xor.json"

// Build trains an XOR function with a single output: the probability that the
// answer is 1. With "1" as argument it continues training a saved model.
func Build(ctx context.Context, args []string) error {
	nn, loaded, err := example.LoadOrNew(model, gonet.Config{
		Inputs: 2,
		Layers: []gonet.Layer{
			{Size: 8, Activation: gonet.Tanh},
			{Size: 1, Activation: gonet.Sigmoid},
		},
		Seed: 1,
	})
	if err != nil {
		return err
	}

	data := gonet.Dataset{
		Inputs:  [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
		Targets: [][]float64{{0}, {1}, {1}, {0}},
	}

	if !loaded || len(args) > 0 && args[0] == "1" {
		result, err := nn.Fit(ctx, data, gonet.TrainConfig{
			Loss:      gonet.BinaryCrossEntropy,
			Optimizer: gonet.Adam{LearningRate: 0.05},
			Epochs:    500,
			Seed:      1,
			OnEpoch:   example.PrintEvery(100),
		})
		if err != nil {
			return err
		}
		fmt.Println("Trained in", result.Duration)
		if err := nn.SaveFile(model); err != nil {
			return err
		}
	}

	return example.PrintPredictions(nn, data.Inputs)
}
