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

	// These are alternatives to ReLU, which also pass on something for negative
	// sums. LeakyReLU multiplies negative sums by 0.01, and ELU approaches -1. GELU
	// and SiLU are smooth.
	LeakyReLU Activation = "leaky_relu"
	ELU       Activation = "elu"
	GELU      Activation = "gelu" // the exact form, not the one with tanh
	SiLU      Activation = "silu" // also called Swish
)

const leakySlope = 0.01 // of LeakyReLU for negative sums

func (a Activation) valid() bool {
	switch a {
	case Linear, Sigmoid, Tanh, ReLU, Softmax, LeakyReLU, ELU, GELU, SiLU:
		return true
	}
	return false
}

// likeReLU reports whether the activation cuts off or weakens negative sums.
func (a Activation) likeReLU() bool {
	return a == ReLU || a == LeakyReLU || a == ELU || a == GELU || a == SiLU
}

// needsSums reports whether chain needs the sums. For the others, the output
// is enough.
func (a Activation) needsSums() bool { return a == GELU || a == SiLU }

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
	case LeakyReLU:
		for i, x := range v {
			if x < 0 {
				v[i] = leakySlope * x
			}
		}
	case ELU:
		for i, x := range v {
			if x < 0 {
				v[i] = math.Expm1(x)
			}
		}
	case GELU:
		for i, x := range v {
			v[i] = x * normalBelow(x)
		}
	case SiLU:
		for i, x := range v {
			v[i] = x / (1 + math.Exp(-x))
		}
	}
}

// chain multiplies each value of delta by the derivative of the activation,
// given its output and, if needsSums, the sums it was computed from. Softmax has
// no such derivative per value; its gradient is part of the CrossEntropy loss.
func (a Activation) chain(delta, sums, output []float64) {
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
	case LeakyReLU:
		for i, y := range output {
			if y < 0 {
				delta[i] *= leakySlope
			}
		}
	case ELU:
		for i, y := range output {
			if y < 0 {
				delta[i] *= y + 1
			}
		}
	case GELU:
		for i, x := range sums {
			delta[i] *= normalBelow(x) + x*math.Exp(-x*x/2)/math.Sqrt(2*math.Pi)
		}
	case SiLU:
		for i, x := range sums {
			y := 1 / (1 + math.Exp(-x))
			delta[i] *= y + x*y*(1-y)
		}
	}
}

// normalBelow returns the chance that a normally distributed number is below x.
func normalBelow(x float64) float64 { return math.Erfc(-x/math.Sqrt2) / 2 }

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
