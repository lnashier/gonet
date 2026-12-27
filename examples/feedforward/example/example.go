// Package example holds what the examples have in common.
package example

import (
	"errors"
	"fmt"
	"io/fs"
	"math"

	"github.com/lnashier/gonet"
)

// LoadOrNew loads the named model, or creates one if the file does not exist.
func LoadOrNew(name string, cfg gonet.Config) (nn *gonet.Network, loaded bool, err error) {
	nn, err = gonet.LoadFile(name)
	if errors.Is(err, fs.ErrNotExist) {
		fmt.Println("Creating a new network")
		nn, err = gonet.New(cfg)
		return nn, false, err
	}
	if err != nil {
		return nil, false, err
	}
	fmt.Println("Loaded", name)
	return nn, true, nil
}

// PrintEvery returns a function for TrainConfig.OnEpoch that prints the first
// epoch and then every n-th.
func PrintEvery(n int) func(gonet.Epoch) {
	return func(e gonet.Epoch) {
		if e.Number != 1 && e.Number%n != 0 {
			return
		}
		fmt.Printf("Epoch %d: loss %.6f", e.Number, e.TrainLoss)
		if !math.IsNaN(e.ValidationLoss) {
			fmt.Printf(", validation loss %.6f", e.ValidationLoss)
		}
		fmt.Println()
	}
}

// PrintPredictions prints the network's output for each input.
func PrintPredictions(nn *gonet.Network, inputs [][]float64) error {
	outputs, err := nn.PredictBatch(inputs)
	if err != nil {
		return err
	}
	for i, output := range outputs {
		fmt.Printf("%v -> %.4f\n", inputs[i], output)
	}
	return nil
}
