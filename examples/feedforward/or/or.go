package or

import (
	"context"
	"fmt"

	"feedforward/example"

	"github.com/lnashier/gonet"
)

// Build trains an OR function. One node is enough to learn it, so there is no
// hidden layer.
func Build(ctx context.Context) error {
	nn, err := gonet.New(gonet.Config{
		Inputs: 2,
		Layers: []gonet.Layer{{Size: 1, Activation: gonet.Sigmoid}},
		Seed:   1,
	})
	if err != nil {
		return err
	}

	data := gonet.Dataset{
		Inputs:  [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
		Targets: [][]float64{{0}, {1}, {1}, {1}},
	}
	result, err := nn.Fit(ctx, data, gonet.TrainConfig{
		Loss:      gonet.BinaryCrossEntropy,
		Optimizer: gonet.Adam{LearningRate: 0.05},
		Epochs:    1000,
		Seed:      1,
		OnEpoch:   example.PrintEvery(200),
	})
	if err != nil {
		return err
	}
	fmt.Println("Trained in", result.Duration)

	return example.PrintPredictions(nn, data.Inputs)
}
