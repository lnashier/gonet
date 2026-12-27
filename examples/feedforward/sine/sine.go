package sine

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"feedforward/example"

	"github.com/lnashier/gonet"
)

const model = "bin/sine.json"

// samples returns random angles from 0 to 2*pi and their sines.
func samples(n int) gonet.Dataset {
	var data gonet.Dataset
	for range n {
		x := rand.Float64() * 2 * math.Pi
		data.Inputs = append(data.Inputs, []float64{x})
		data.Targets = append(data.Targets, []float64{math.Sin(x)})
	}
	return data
}

// Build trains a sine function, as an example of predicting a number. With "1"
// as argument it continues training a saved model.
func Build(ctx context.Context, args []string) error {
	nn, loaded, err := example.LoadOrNew(model, gonet.Config{
		Inputs: 1,
		Layers: []gonet.Layer{
			{Size: 64, Activation: gonet.Tanh},
			{Size: 1, Activation: gonet.Linear},
		},
		Seed: 1,
	})
	if err != nil {
		return err
	}

	if !loaded || len(args) > 0 && args[0] == "1" {
		validation := samples(1000)
		result, err := nn.Fit(ctx, samples(10000), gonet.TrainConfig{
			Loss:       gonet.MeanSquaredError,
			Optimizer:  gonet.Adam{LearningRate: 0.002},
			Epochs:     300,
			Validation: &validation,
			Patience:   50,
			OnEpoch:    example.PrintEvery(50),
		})
		if err != nil {
			return err
		}
		fmt.Printf("Trained in %v, best epoch %d\n", result.Duration, result.BestEpoch)
		if err := nn.SaveFile(model); err != nil {
			return err
		}
	}

	unseen := samples(10)
	outputs, err := nn.PredictBatch(unseen.Inputs)
	if err != nil {
		return err
	}
	for i, output := range outputs {
		fmt.Printf("sin(%.4f) = %.4f, predicted %.4f\n", unseen.Inputs[i][0], unseen.Targets[i][0], output[0])
	}
	return nil
}
