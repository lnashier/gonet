package xorclassification

import (
	"context"
	"fmt"

	"feedforward/example"

	"github.com/lnashier/gonet"
)

const model = "bin/xorclassification.json"

// Build trains the network to predict the XOR output as one of two classes.
// There is one output per class: the probability that the input belongs to it.
// With "1" as argument it continues training a saved model.
func Build(ctx context.Context, args []string) error {
	nn, loaded, err := example.LoadOrNew(model, gonet.Config{
		Inputs: 2,
		Layers: []gonet.Layer{
			{Size: 8, Activation: gonet.Tanh},
			{Size: 2, Activation: gonet.Softmax},
		},
		Seed: 1,
	})
	if err != nil {
		return err
	}

	inputs := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	labels := []int{0, 1, 1, 0}

	if !loaded || len(args) > 0 && args[0] == "1" {
		data := gonet.Dataset{Inputs: inputs}
		for _, label := range labels {
			data.Targets = append(data.Targets, gonet.OneHot(label, 2))
		}
		result, err := nn.Fit(ctx, data, gonet.TrainConfig{
			Loss:      gonet.CrossEntropy,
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

	outputs, err := nn.PredictBatch(inputs)
	if err != nil {
		return err
	}
	for i, output := range outputs {
		fmt.Printf("%v -> %.4f, class %d, want %d\n", inputs[i], output, gonet.Argmax(output), labels[i])
	}
	return nil
}
