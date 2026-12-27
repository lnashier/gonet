package gonet

import (
	"fmt"
	"math"
)

// Loss measures how far predictions are from their targets. Training minimizes
// it. Each loss works only with certain activations of the output layer.
type Loss string

const (
	// MeanSquaredError is for regression. It works with every output
	// activation except Softmax.
	MeanSquaredError Loss = "mse"
	// BinaryCrossEntropy is for independent yes/no outputs, with targets from
	// 0 to 1. The output activation must be Sigmoid.
	BinaryCrossEntropy Loss = "binary_cross_entropy"
	// CrossEntropy is for choosing one class out of many, with targets that
	// add up to 1, such as those from OneHot. The output activation must be Softmax.
	CrossEntropy Loss = "cross_entropy"
)

// check returns an error if the loss does not fit the output activation.
func (l Loss) check(output Activation) error {
	ok := false
	switch l {
	case MeanSquaredError:
		ok = output != Softmax
	case BinaryCrossEntropy:
		ok = output == Sigmoid
	case CrossEntropy:
		ok = output == Softmax
	default:
		return fmt.Errorf("%w: unknown loss %q", ErrConfig, l)
	}
	if !ok {
		return fmt.Errorf("%w: loss %q does not work with output activation %q", ErrConfig, l, output)
	}
	return nil
}

// checkTarget returns an error if the target, which must be finite, does not
// suit the loss.
func (l Loss) checkTarget(target []float64) error {
	total := 0.0
	for i, t := range target {
		if l != MeanSquaredError && (t < 0 || t > 1) {
			return fmt.Errorf("%w: value %d is %v, must be from 0 to 1", ErrValue, i, t)
		}
		total += t
	}
	if l == CrossEntropy && math.Abs(total-1) > 1e-6 {
		return fmt.Errorf("%w: values add up to %v, must add up to 1", ErrValue, total)
	}
	return nil
}

// measure returns the loss of one sample. The cross-entropies are computed
// from sums, the output layer's values before activation, because the logarithm
// of an output that was rounded to 0 is infinite.
func (l Loss) measure(sums, output, target []float64) float64 {
	loss := 0.0
	switch l {
	case MeanSquaredError:
		for i, t := range target {
			loss += (output[i] - t) * (output[i] - t)
		}
		loss /= float64(len(target))
	case BinaryCrossEntropy:
		for i, t := range target {
			s := sums[i]
			loss += max(s, 0) - s*t + math.Log1p(math.Exp(-math.Abs(s)))
		}
		loss /= float64(len(target))
	case CrossEntropy:
		largest := math.Inf(-1)
		for _, s := range sums {
			largest = max(largest, s)
		}
		total := 0.0
		for _, s := range sums {
			total += math.Exp(s - largest)
		}
		logTotal := math.Log(total)
		for i, t := range target {
			loss += t * (largest - sums[i] + logTotal)
		}
	}
	return loss
}

// gradient writes the derivative of the sample's loss with respect to each of
// the output layer's sums to delta.
func (l Loss) gradient(delta, sums, output, target []float64, activation Activation) {
	n := float64(len(target))
	switch l {
	case MeanSquaredError:
		for i, t := range target {
			delta[i] = 2 * (output[i] - t) / n
		}
		activation.chain(delta, sums, output)
	case BinaryCrossEntropy:
		for i, t := range target {
			delta[i] = (output[i] - t) / n
		}
	case CrossEntropy:
		for i, t := range target {
			delta[i] = output[i] - t
		}
	}
}

// Dataset holds samples: Targets[i] is the expected output for Inputs[i].
type Dataset struct {
	Inputs  [][]float64
	Targets [][]float64

	// Weights says how much each sample counts in the loss, compared with the
	// others: one with weight 2 counts like two samples. Only the ratios matter.
	// It is optional; without it, all samples count the same. BalancedWeights
	// returns weights for data in which some classes are rare.
	Weights []float64
}

// meanWeight returns the average weight of the samples, or 1 without weights.
func (d Dataset) meanWeight() float64 {
	if len(d.Weights) == 0 {
		return 1
	}
	total := 0.0
	for _, w := range d.Weights {
		total += w
	}
	return total / float64(len(d.Weights))
}

func (d Dataset) checkWeights() error {
	if len(d.Weights) == 0 {
		return nil
	}
	if len(d.Weights) != len(d.Inputs) {
		return fmt.Errorf("%w: got %d inputs but %d weights", ErrShape, len(d.Inputs), len(d.Weights))
	}
	for i, w := range d.Weights {
		if !(w >= 0) || !finite(w) {
			return fmt.Errorf("weight %d: %w: %v, must be finite and not negative", i, ErrValue, w)
		}
	}
	if mean := d.meanWeight(); !(mean > 0) || !finite(mean) {
		return fmt.Errorf("%w: the average weight is %v, must be positive and finite", ErrValue, mean)
	}
	return nil
}

func (nn *Network) checkData(data Dataset, loss Loss) error {
	if len(data.Inputs) != len(data.Targets) {
		return fmt.Errorf("%w: got %d inputs but %d targets", ErrShape, len(data.Inputs), len(data.Targets))
	}
	if len(data.Inputs) == 0 {
		return fmt.Errorf("%w: no samples", ErrShape)
	}
	if err := data.checkWeights(); err != nil {
		return err
	}
	outputs := len(nn.output().biases)
	for i, input := range data.Inputs {
		if err := nn.checkInput(input); err != nil {
			return fmt.Errorf("input %d: %w", i, err)
		}
		target := data.Targets[i]
		if len(target) != outputs {
			return fmt.Errorf("target %d: %w: got %d values, want %d", i, ErrShape, len(target), outputs)
		}
		if err := nn.targetScaling.checkValues(target); err != nil {
			return fmt.Errorf("target %d: %w", i, err)
		}
		if err := loss.checkTarget(target); err != nil {
			return fmt.Errorf("target %d: %w", i, err)
		}
	}
	return nil
}

func (nn *Network) output() *layer {
	return &nn.layers[len(nn.layers)-1]
}

// Evaluate returns the average loss of the network's predictions for data, using
// data.Weights if they are set. It does not change the network. With Config.TargetScaling, the loss is measured on
// the scaled values. It returns ErrValue if the loss is not finite.
func (nn *Network) Evaluate(data Dataset, loss Loss) (float64, error) {
	if err := loss.check(nn.output().activation); err != nil {
		return 0, fmt.Errorf("gonet: %w", err)
	}
	if err := nn.checkData(data, loss); err != nil {
		return 0, fmt.Errorf("gonet: %w", err)
	}
	average := newBatch(nn, loss, len(data.Inputs)).averageLoss(data)
	if !finite(average) {
		return 0, fmt.Errorf("gonet: %w: the loss is %v, because an input, a target or the weights are too large",
			ErrValue, average)
	}
	return average, nil
}
