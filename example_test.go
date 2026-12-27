package gonet_test

import (
	"context"
	"fmt"
	"log"

	"github.com/lnashier/gonet"
)

// Train a network on XOR and use it.
func Example() {
	nn, err := gonet.New(gonet.Config{
		Inputs: 2,
		Layers: []gonet.Layer{
			{Size: 8, Activation: gonet.Tanh},
			{Size: 1, Activation: gonet.Sigmoid},
		},
		Seed: 1,
	})
	if err != nil {
		log.Fatal(err)
	}

	data := gonet.Dataset{
		Inputs:  [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}},
		Targets: [][]float64{{0}, {1}, {1}, {0}},
	}
	_, err = nn.Fit(context.Background(), data, gonet.TrainConfig{
		Loss:      gonet.BinaryCrossEntropy,
		Optimizer: gonet.Adam{LearningRate: 0.05},
		Epochs:    500,
		Seed:      1,
	})
	if err != nil {
		log.Fatal(err)
	}

	for _, input := range data.Inputs {
		output, err := nn.Predict(input)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%v -> %.1f\n", input, output[0])
	}
	// Output:
	// [0 0] -> 0.0
	// [0 1] -> 1.0
	// [1 0] -> 1.0
	// [1 1] -> 0.0
}
