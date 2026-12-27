package main

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"time"

	"github.com/lnashier/gonet"
)

const topN = 100 // transactions a review team could look at

func modelName(folder string, seed int) string {
	return filepath.Join(folder, fmt.Sprintf("fraud-%02d.json", seed))
}

// train trains one network per seed and saves them in folder. It does not
// look at the test data.
func train(ctx context.Context, data splits, folder string, seeds int, decay float64) error {
	training, validation := dataset(data.training), dataset(data.validation)
	scaling, err := gonet.Standardize(training.Inputs)
	if err != nil {
		return err
	}
	for seed := 1; seed <= seeds; seed++ {
		nn, err := gonet.New(gonet.Config{
			Inputs:  inputs,
			Scaling: scaling,
			Layers: []gonet.Layer{
				{Size: 32, Activation: gonet.ReLU},
				{Size: 16, Activation: gonet.ReLU},
				{Size: 1, Activation: gonet.Sigmoid},
			},
			Seed: uint64(seed),
		})
		if err != nil {
			return err
		}
		// The learning rate and batch size did best on the validation data, out of
		// 0.0003, 0.001 and 0.003 with batches of 64, 256 and 1024. The differences
		// were small.
		result, err := nn.Fit(ctx, training, gonet.TrainConfig{
			Loss:       gonet.BinaryCrossEntropy,
			Optimizer:  gonet.Adam{LearningRate: 0.003, WeightDecay: decay},
			Epochs:     100,
			BatchSize:  1024,
			Seed:       uint64(seed),
			Validation: &validation,
			Patience:   10,
		})
		if err != nil {
			return err
		}
		scores, err := score(nn, validation.Inputs)
		if err != nil {
			return err
		}
		precision, err := gonet.AveragePrecision(labels(data.validation), scores)
		if err != nil {
			return err
		}
		fmt.Printf("Seed %d: %d epochs, best %d, %v, validation average precision %.4f\n", seed,
			result.Epochs, result.BestEpoch, result.Duration.Round(time.Millisecond),
			precision)
		if err := nn.SaveFile(modelName(folder, seed)); err != nil {
			return err
		}
	}
	return nil
}

// test measures the saved networks on the test data.
func test(data splits, folder string, seeds int) error {
	inputs, frauds := dataset(data.test).Inputs, labels(data.test)
	var precisions []float64
	for seed := 1; seed <= seeds; seed++ {
		nn, err := gonet.LoadFile(modelName(folder, seed))
		if err != nil {
			return err
		}
		start := time.Now()
		scores, err := score(nn, inputs)
		if err != nil {
			return err
		}
		each := time.Since(start) / time.Duration(len(inputs))
		precision, err := gonet.AveragePrecision(frauds, scores)
		if err != nil {
			return err
		}
		precisions = append(precisions, precision)
		fmt.Printf("Seed %d: average precision %.4f, frauds in the top %d: %d of %d, %v per transaction\n",
			seed, precision, topN, caught(scores, frauds, topN), countFrauds(data.test), each)
	}
	sum := 0.0
	for _, p := range precisions {
		sum += p
	}
	fmt.Printf("Average precision: mean %.4f, from %.4f to %.4f\n",
		sum/float64(len(precisions)), slices.Min(precisions), slices.Max(precisions))
	return nil
}

// score returns the network's fraud probability for each input. It scores them
// one at a time, as a service would.
func score(nn *gonet.Network, inputs [][]float64) ([]float64, error) {
	scores := make([]float64, len(inputs))
	for i, input := range inputs {
		output, err := nn.Predict(input)
		if err != nil {
			return nil, err
		}
		scores[i] = output[0]
	}
	return scores, nil
}
