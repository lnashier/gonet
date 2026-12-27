package gonet

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"
)

var (
	activations = []Activation{Linear, Sigmoid, Tanh, ReLU, Softmax, LeakyReLU, ELU, GELU, SiLU}
	losses      = []Loss{MeanSquaredError, BinaryCrossEntropy, CrossEntropy}
)

// identity returns a network whose output sums are its inputs.
func identity(size int, activation Activation) *Network {
	l := layer{activation: activation, weights: make([]float64, size*size), biases: make([]float64, size)}
	for i := range size {
		l.weights[i*size+i] = 1
	}
	return &Network{inputs: size, layers: []layer{l}}
}

func TestLossPairs(t *testing.T) {
	want := map[string]bool{
		"mse linear": true, "mse sigmoid": true, "mse tanh": true, "mse relu": true,
		"mse leaky_relu": true, "mse elu": true, "mse gelu": true, "mse silu": true,
		"binary_cross_entropy sigmoid": true,
		"cross_entropy softmax":        true,
	}
	for _, loss := range append(losses, "", "hinge") {
		for _, a := range activations {
			err := loss.check(a)
			if name := fmt.Sprintf("%s %s", loss, a); want[name] != (err == nil) {
				t.Errorf("%s: err = %v", name, err)
			}
			if err != nil && !errors.Is(err, ErrConfig) {
				t.Errorf("err = %v, want ErrConfig", err)
			}
		}
	}
}

func TestEvaluate(t *testing.T) {
	ln := math.Log
	tests := []struct {
		name       string
		activation Activation
		loss       Loss
		data       Dataset
		want       float64
	}{
		// ((1-0)^2 + (2-4)^2) / 2 = 2.5 and 0
		{"mse", Linear, MeanSquaredError, Dataset{Inputs: [][]float64{{1, 2}, {3, 3}}, Targets: [][]float64{{0, 4}, {3, 3}}}, 1.25},
		// Outputs are 0.75 and 0.5.
		{"binary", Sigmoid, BinaryCrossEntropy, Dataset{Inputs: [][]float64{{ln(3), 0}}, Targets: [][]float64{{1, 0}}}, -(ln(0.75) + ln(0.5)) / 2},
		{"binary, soft target", Sigmoid, BinaryCrossEntropy, Dataset{Inputs: [][]float64{{ln(3)}}, Targets: [][]float64{{0.5}}}, -(ln(0.75) + ln(0.25)) / 2},
		// Outputs are 0.125, 0.25 and 0.625.
		{"cross", Softmax, CrossEntropy, Dataset{Inputs: [][]float64{{ln(1), ln(2), ln(5)}}, Targets: [][]float64{{0, 1, 0}}}, -ln(0.25)},
		// Confident predictions, right and wrong, stay exact and finite.
		{"binary, right", Sigmoid, BinaryCrossEntropy, Dataset{Inputs: [][]float64{{1000, -1000}}, Targets: [][]float64{{1, 0}}}, 0},
		{"binary, wrong", Sigmoid, BinaryCrossEntropy, Dataset{Inputs: [][]float64{{1000, -1000}}, Targets: [][]float64{{0, 1}}}, 1000},
		{"cross, right", Softmax, CrossEntropy, Dataset{Inputs: [][]float64{{1000, -1000}}, Targets: [][]float64{{1, 0}}}, 0},
		{"cross, wrong", Softmax, CrossEntropy, Dataset{Inputs: [][]float64{{1000, -1000}}, Targets: [][]float64{{0, 1}}}, 2000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := identity(len(tt.data.Inputs[0]), tt.activation).Evaluate(tt.data, tt.loss)
			if err != nil || math.Abs(got-tt.want) > 1e-12 {
				t.Errorf("Evaluate = %v, %v, want %v", got, err, tt.want)
			}
		})
	}
}

func TestInvalidData(t *testing.T) {
	in := [][]float64{{1, 2}}
	tests := []struct {
		name       string
		activation Activation
		loss       Loss
		data       Dataset
		want       error
	}{
		{"wrong pair", Linear, CrossEntropy, Dataset{Inputs: in, Targets: [][]float64{{1, 0}}}, ErrConfig},
		{"empty", Linear, MeanSquaredError, Dataset{}, ErrShape},
		{"missing target", Linear, MeanSquaredError, Dataset{Inputs: in, Targets: nil}, ErrShape},
		{"short input", Linear, MeanSquaredError, Dataset{Inputs: [][]float64{{1}}, Targets: [][]float64{{1, 0}}}, ErrShape},
		{"short target", Linear, MeanSquaredError, Dataset{Inputs: in, Targets: [][]float64{{1}}}, ErrShape},
		{"NaN input", Linear, MeanSquaredError, Dataset{Inputs: [][]float64{{1, math.NaN()}}, Targets: [][]float64{{1, 0}}}, ErrValue},
		{"infinite target", Linear, MeanSquaredError, Dataset{Inputs: in, Targets: [][]float64{{1, math.Inf(1)}}}, ErrValue},
		{"NaN target", Softmax, CrossEntropy, Dataset{Inputs: in, Targets: [][]float64{{math.NaN(), 1}}}, ErrValue},
		{"binary target above 1", Sigmoid, BinaryCrossEntropy, Dataset{Inputs: in, Targets: [][]float64{{2, 0}}}, ErrValue},
		{"binary target below 0", Sigmoid, BinaryCrossEntropy, Dataset{Inputs: in, Targets: [][]float64{{-1, 0}}}, ErrValue},
		{"class target not adding up", Softmax, CrossEntropy, Dataset{Inputs: in, Targets: [][]float64{{1, 1}}}, ErrValue},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			nn := identity(2, tt.activation)
			if _, err := nn.Evaluate(tt.data, tt.loss); !errors.Is(err, tt.want) {
				t.Errorf("Evaluate: err = %v, want %v", err, tt.want)
			}
			cfg := TrainConfig{Loss: tt.loss, Optimizer: Adam{}, Epochs: 1}
			if _, err := nn.Fit(context.Background(), tt.data, cfg); !errors.Is(err, tt.want) {
				t.Errorf("Fit: err = %v, want %v", err, tt.want)
			}
		})
	}
}

// TestGradients compares the gradient of every weight and bias with a
// numerical one, for every accepted combination of activations and loss.
func TestGradients(t *testing.T) {
	for _, loss := range losses {
		for _, output := range activations {
			if loss.check(output) != nil {
				continue
			}
			for _, hidden := range activations {
				if hidden == Softmax {
					continue
				}
				t.Run(fmt.Sprintf("%s-%s-%s", hidden, output, loss), func(t *testing.T) {
					testGradient(t, hidden, output, loss, Scaling{}, Scaling{})
				})
			}
		}
	}
}

func TestGradientsWithScaling(t *testing.T) {
	a := Scaling{Offsets: []float64{0.1, -1, 0}, Scales: []float64{2, 0.5, 3}}
	b := Scaling{Offsets: []float64{-0.5, 1, 0.2}, Scales: []float64{0.4, 2, 3}}
	testGradient(t, Tanh, Softmax, CrossEntropy, a, Scaling{})
	testGradient(t, Tanh, Linear, MeanSquaredError, a, b)
}

func TestGradientsWithWeights(t *testing.T) {
	testGradient(t, Tanh, Softmax, CrossEntropy, Scaling{}, Scaling{}, 0.5, 0, 4)
	testGradient(t, Tanh, Linear, MeanSquaredError, Scaling{}, Scaling{}, 0.5, 0, 4)
}

func testGradient(t *testing.T, hidden, output Activation, loss Loss, scaling, targetScaling Scaling, weights ...float64) {
	nn := mustNew(t, Config{Inputs: 3, Scaling: scaling, TargetScaling: targetScaling, Layers: []Layer{{5, hidden}, {4, hidden}, {3, output}}, Seed: 3})
	for _, l := range nn.layers {
		for i := range l.biases {
			l.biases[i] = 0.1 * float64(i+1)
		}
	}
	data := Dataset{
		Inputs:  [][]float64{{0.3, -0.7, 0.5}, {-1.2, 0.4, 0.9}, {0.8, 0.6, -0.1}},
		Targets: [][]float64{{1, 0, 0}, {0.2, 0.5, 0.3}, {0, 0, 1}},
		Weights: weights,
	}

	params := nn.params()
	grads := zerosLike(params)
	newBatch(nn, loss, 2).gradient(data, data.meanWeight(), []int{0, 1, 2}, grads, 0) // in two blocks

	const h = 1e-6
	evaluate := func() float64 {
		v, err := nn.Evaluate(data, loss)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	nonzero := 0
	for i := range params {
		for j, v := range params[i] {
			params[i][j] = v + h
			up := evaluate()
			params[i][j] = v - h
			down := evaluate()
			params[i][j] = v
			want := (up - down) / (2 * h)
			if math.Abs(grads[i][j]-want) > 1e-8 {
				t.Errorf("params[%d][%d]: gradient = %v, want %v", i, j, grads[i][j], want)
			}
			if want != 0 {
				nonzero++
			}
		}
	}
	if nonzero < 20 {
		t.Errorf("only %d gradients are not zero; the test proves little", nonzero)
	}
}
