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

// Records can hold text and missing values. Here, only customers without a
// known age or from DE buy.
func ExampleNewEncoder() {
	columns := []gonet.Column{{Name: "age", Type: gonet.Number}, {Name: "country", Type: gonet.Category}}
	records := []gonet.Record{
		{"age": 25, "country": "US"},
		{"age": 60, "country": "US"},
		{"age": 30, "country": "DE"},
		{"age": 55, "country": "DE"},
		{"country": "US"},
		{"country": "DE"},
	}
	encoder, err := gonet.NewEncoder(columns, records)
	if err != nil {
		log.Fatal(err)
	}
	inputs, err := encoder.EncodeAll(records)
	if err != nil {
		log.Fatal(err)
	}
	nn, err := gonet.New(gonet.Config{
		Encoder: encoder,
		Layers:  []gonet.Layer{{Size: 8, Activation: gonet.Tanh}, {Size: 1, Activation: gonet.Sigmoid}},
		Seed:    1,
	})
	if err != nil {
		log.Fatal(err)
	}
	data := gonet.Dataset{Inputs: inputs, Targets: [][]float64{{0}, {0}, {1}, {1}, {1}, {1}}}
	_, err = nn.Fit(context.Background(), data, gonet.TrainConfig{
		Loss:      gonet.BinaryCrossEntropy,
		Optimizer: gonet.Adam{LearningRate: 0.05},
		Epochs:    500,
		Seed:      1,
	})
	if err != nil {
		log.Fatal(err)
	}

	for _, record := range []gonet.Record{{"age": 40, "country": "US"}, {"age": 40, "country": "DE"}, {"country": "US"}} {
		output, err := nn.PredictRecord(record)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%v -> %.1f\n", record, output[0])
	}
	// Output:
	// map[age:40 country:US] -> 0.0
	// map[age:40 country:DE] -> 1.0
	// map[country:US] -> 1.0
}
