package mnist

import (
	"context"
	"errors"
	"fmt"

	"feedforward/example"

	"github.com/lnashier/gonet"
)

const (
	model   = "bin/mnist.json"
	pixels  = 28 * 28
	classes = 10
	// The last training images are used for validation instead of training.
	validationSize = 5000
)

// Build trains a network to recognize handwritten digits. Its arguments are
// the files with the training images, training labels, test images and test
// labels. With "1" as fifth argument it continues training a saved model.
func Build(ctx context.Context, args []string) error {
	if len(args) < 4 {
		return errors.New("mnist needs four files: training images, training labels, test images, test labels")
	}

	nn, loaded, err := example.LoadOrNew(model, gonet.Config{
		Inputs:  pixels,
		Scaling: pixelScaling(),
		Layers: []gonet.Layer{
			{Size: 128, Activation: gonet.ReLU},
			{Size: classes, Activation: gonet.Softmax},
		},
		Seed: 1,
	})
	if err != nil {
		return err
	}

	if !loaded || len(args) > 4 && args[4] == "1" {
		data, _, err := loadDataset(args[0], args[1])
		if err != nil {
			return err
		}
		if err := train(ctx, nn, data); err != nil {
			return err
		}
		if err := nn.SaveFile(model); err != nil {
			return err
		}
	}

	data, labels, err := loadDataset(args[2], args[3])
	if err != nil {
		return err
	}
	outputs, err := nn.PredictBatch(data.Inputs)
	if err != nil {
		return err
	}
	correct := 0
	for i, output := range outputs {
		if gonet.Argmax(output) == int(labels[i]) {
			correct++
		}
	}
	fmt.Printf("Test images: %d, correct: %d, accuracy: %.2f%%\n",
		len(outputs), correct, 100*float64(correct)/float64(len(outputs)))
	return nil
}

// pixelScaling turns pixels from 0 to 255 into values from 0 to 1.
func pixelScaling() gonet.Scaling {
	s := gonet.Scaling{Offsets: make([]float64, pixels), Scales: make([]float64, pixels)}
	for i := range s.Scales {
		s.Scales[i] = 255
	}
	return s
}

func train(ctx context.Context, nn *gonet.Network, data gonet.Dataset) error {
	split := len(data.Inputs) - validationSize
	if split <= 0 {
		return fmt.Errorf("need more than %d training images, got %d", validationSize, len(data.Inputs))
	}
	training := gonet.Dataset{Inputs: data.Inputs[:split], Targets: data.Targets[:split]}
	validation := gonet.Dataset{Inputs: data.Inputs[split:], Targets: data.Targets[split:]}

	fmt.Printf("Training on %d images, validating on %d\n", len(training.Inputs), len(validation.Inputs))
	result, err := nn.Fit(ctx, training, gonet.TrainConfig{
		Loss:       gonet.CrossEntropy,
		Optimizer:  gonet.Adam{},
		Epochs:     20,
		Seed:       1,
		Validation: &validation,
		Patience:   3,
		OnEpoch:    example.PrintEvery(1),
	})
	if errors.Is(err, context.Canceled) && result.BestEpoch > 0 {
		// The network has the weights of the best epoch, which are worth saving.
		fmt.Println("Training was stopped")
	} else if err != nil {
		return err
	}
	fmt.Printf("Trained in %v, best epoch %d\n", result.Duration, result.BestEpoch)
	return nil
}
