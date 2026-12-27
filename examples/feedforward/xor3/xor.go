package xor3

import (
	"context"
	"fmt"

	"feedforward/example"

	"github.com/lnashier/gonet"
)

// Build trains a 3 variable XOR function: 1 when an odd number of inputs are 1.
func Build(ctx context.Context) error {
	nn, err := gonet.New(gonet.Config{
		Inputs: 3,
		Layers: []gonet.Layer{
			{Size: 16, Activation: gonet.Tanh},
			// Sigmoid keeps the output between 0 and 1, which suits a yes/no
			// answer.
			{Size: 1, Activation: gonet.Sigmoid},
		},
		Seed: 1,
	})
	if err != nil {
		return err
	}

	data := gonet.Dataset{
		Inputs: [][]float64{
			{0, 0, 0},
			{0, 0, 1},
			{0, 1, 0},
			{0, 1, 1},
			{1, 0, 0},
			{1, 0, 1},
			{1, 1, 0},
			{1, 1, 1},
		},
		Targets: [][]float64{{0}, {1}, {1}, {0}, {1}, {0}, {0}, {1}},
	}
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

	return example.PrintPredictions(nn, data.Inputs)
}
