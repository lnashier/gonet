package gonet

import "math"

// Activation is the function a layer applies to its weighted sums.
type Activation string

const (
	Linear  Activation = "linear"
	Sigmoid Activation = "sigmoid"
	Tanh    Activation = "tanh"
	ReLU    Activation = "relu"
	Softmax Activation = "softmax" // output layer only
)

func (a Activation) valid() bool {
	switch a {
	case Linear, Sigmoid, Tanh, ReLU, Softmax:
		return true
	}
	return false
}

// apply replaces the weighted sums in v with the layer's output.
func (a Activation) apply(v []float64) {
	switch a {
	case Sigmoid:
		for i, x := range v {
			v[i] = 1 / (1 + math.Exp(-x))
		}
	case Tanh:
		for i, x := range v {
			v[i] = math.Tanh(x)
		}
	case ReLU:
		for i, x := range v {
			v[i] = max(x, 0)
		}
	case Softmax:
		softmax(v)
	}
}

// chain multiplies each value of delta by the derivative of the activation,
// given the activation's output. Softmax has no such derivative per value; its
// gradient is part of the CrossEntropy loss.
func (a Activation) chain(delta, output []float64) {
	switch a {
	case Sigmoid:
		for i, y := range output {
			delta[i] *= y * (1 - y)
		}
	case Tanh:
		for i, y := range output {
			delta[i] *= 1 - y*y
		}
	case ReLU:
		for i, y := range output {
			if y <= 0 {
				delta[i] = 0
			}
		}
	}
}

func softmax(v []float64) {
	// Subtracting the largest value keeps the exponentials from overflowing
	// and does not change the result.
	largest := math.Inf(-1)
	for _, x := range v {
		largest = max(largest, x)
	}
	sum := 0.0
	for i, x := range v {
		v[i] = math.Exp(x - largest)
		sum += v[i]
	}
	for i := range v {
		v[i] /= sum
	}
}
