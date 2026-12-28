package onnx_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/lnashier/gonet"
	"github.com/lnashier/gonet/onnx"
	"github.com/lnashier/gonet/wordpiece"
)

// A small network that gonet exports, in place of a model file.
func smallModel() *bytes.Buffer {
	nn, err := gonet.New(gonet.Config{Inputs: 3, Layers: []gonet.Layer{{Size: 2, Activation: gonet.Softmax}}, Seed: 1})
	if err != nil {
		log.Fatal(err)
	}
	var file bytes.Buffer
	if err := nn.ExportONNX(&file); err != nil {
		log.Fatal(err)
	}
	return &file
}

func Example() {
	model, err := onnx.Load(smallModel()) // or onnx.LoadFile("model.onnx")
	if err != nil {
		log.Fatal(err)
	}
	input, output := model.Inputs()[0], model.Outputs()[0]

	// Four samples with three numbers each.
	numbers := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	results, err := model.Run(context.Background(), map[string]onnx.Tensor{
		input.Name: onnx.Floats(numbers, 4, 3),
	})
	if err != nil {
		log.Fatal(err)
	}
	probabilities := results[output.Name]
	fmt.Println("shape:", probabilities.Shape())
	fmt.Printf("first sample adds up to %.2f\n", probabilities.Floats()[0]+probabilities.Floats()[1])
	// Output:
	// shape: [4 2]
	// first sample adds up to 1.00
}

func ExampleModel_Inputs() {
	model, err := onnx.Load(smallModel())
	if err != nil {
		log.Fatal(err)
	}
	for _, in := range model.Inputs() {
		fmt.Printf("%q takes shape %v, integers: %v\n", in.Name, in.Shape, in.Ints) // -1 means any size
	}
	// Output:
	// "input" takes shape [-1 3], integers: false
}

// A language model takes the numbers of word parts, which package wordpiece
// finds.
func ExampleModel_Run_text() {
	words, err := wordpiece.LoadFile("tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	model, err := onnx.LoadFile("model.onnx")
	if err != nil {
		log.Fatal(err)
	}

	batch, err := words.Encode(256, "How do I reset my password?", "Where is my parcel?")
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := model.Run(context.Background(), map[string]onnx.Tensor{
		"input_ids":      onnx.Ints(batch.IDs, batch.Shape...),
		"attention_mask": onnx.Ints(batch.Mask, batch.Shape...),
		"token_type_ids": onnx.Ints(batch.Types, batch.Shape...),
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(outputs["last_hidden_state"].Shape())
}

// Run stops when the context is done, such as when a user has gone.
func ExampleModel_Run_cancel() {
	model, err := onnx.Load(smallModel())
	if err != nil {
		log.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	cancel() // as if the time were over
	_, err = model.Run(ctx, map[string]onnx.Tensor{
		model.Inputs()[0].Name: onnx.Floats([]float32{1, 2, 3}, 1, 3),
	})
	fmt.Println(errors.Is(err, context.Canceled))
	// Output: true
}
