package gonet

import (
	"fmt"
	"math"

	"github.com/lnashier/gonet/internal/cpu"
)

// Optimizer decides how training changes the weights. Use SGD or Adam; other
// packages cannot implement it.
type Optimizer interface {
	check() error
	// start returns a function that updates params, which are laid out as by
	// Network.params, from their gradients. It is called once per batch and
	// keeps the optimizer's state between calls.
	start(params [][]float64) (step func(grads [][]float64))
}

// SGD is stochastic gradient descent, with optional momentum. It needs more
// tuning than Adam.
type SGD struct {
	LearningRate float64 // required
	Momentum     float64 // from 0 up to, but not including, 1; 0 is off
	WeightDecay  float64 // see Adam; 0 is off
}

func (o SGD) check() error {
	if err := checkPositive("SGD.LearningRate", o.LearningRate); err != nil {
		return err
	}
	if err := checkFraction("SGD.Momentum", o.Momentum); err != nil {
		return err
	}
	return checkWeightDecay("SGD", o.LearningRate, o.WeightDecay)
}

func (o SGD) start(params [][]float64) func([][]float64) {
	if o.Momentum == 0 {
		return func(grads [][]float64) {
			shrinkWeights(params, o.LearningRate*o.WeightDecay)
			for i, p := range params {
				if c := cores(len(p), len(p)); c == 1 {
					addScaled(p, -o.LearningRate, grads[i])
				} else {
					cpu.Parallel(c, len(p), func(from, to int) {
						addScaled(p[from:to], -o.LearningRate, grads[i][from:to])
					})
				}
			}
		}
	}
	velocity := zerosLike(params)
	return func(grads [][]float64) {
		shrinkWeights(params, o.LearningRate*o.WeightDecay)
		for i, p := range params {
			if c := cores(len(p), 2*len(p)); c == 1 {
				o.update(p, velocity[i], grads[i])
			} else {
				cpu.Parallel(c, len(p), func(from, to int) {
					o.update(p[from:to], velocity[i][from:to], grads[i][from:to])
				})
			}
		}
	}
}

// update takes a step with momentum for some of the params.
func (o SGD) update(params, velocity, grads []float64) {
	for i, g := range grads {
		velocity[i] = o.Momentum*velocity[i] + g
		params[i] -= o.LearningRate * velocity[i]
	}
}

// Adam adapts the step size of each weight, and is a good first choice. The first
// four fields use the defaults below if they are zero.
type Adam struct {
	LearningRate float64 // default 0.001
	Beta1        float64 // default 0.9
	Beta2        float64 // default 0.999
	Epsilon      float64 // default 1e-8

	// WeightDecay pulls all weights, but not biases, towards 0. This can reduce
	// overfitting, and works best with scaled inputs; see Standardize. Each
	// update shrinks the weights by LearningRate * WeightDecay of their value.
	// 0 is off. Compare 0.01, 0.1 and 1 on validation data.
	WeightDecay float64
}

func (o Adam) withDefaults() Adam {
	if o.LearningRate == 0 {
		o.LearningRate = 0.001
	}
	if o.Beta1 == 0 {
		o.Beta1 = 0.9
	}
	if o.Beta2 == 0 {
		o.Beta2 = 0.999
	}
	if o.Epsilon == 0 {
		o.Epsilon = 1e-8
	}
	return o
}

func (o Adam) check() error {
	o = o.withDefaults()
	if err := checkPositive("Adam.LearningRate", o.LearningRate); err != nil {
		return err
	}
	if err := checkFraction("Adam.Beta1", o.Beta1); err != nil {
		return err
	}
	if err := checkFraction("Adam.Beta2", o.Beta2); err != nil {
		return err
	}
	if err := checkPositive("Adam.Epsilon", o.Epsilon); err != nil {
		return err
	}
	return checkWeightDecay("Adam", o.LearningRate, o.WeightDecay)
}

func (o Adam) start(params [][]float64) func([][]float64) {
	o = o.withDefaults()
	// Running averages of the gradients and of their squares.
	mean, square := zerosLike(params), zerosLike(params)
	steps := 0.0
	return func(grads [][]float64) {
		shrinkWeights(params, o.LearningRate*o.WeightDecay)
		// The averages start at zero; these corrections make up for it.
		steps++
		meanFix := 1 / (1 - math.Pow(o.Beta1, steps))
		squareFix := 1 / (1 - math.Pow(o.Beta2, steps))
		for i, p := range params {
			// Square roots and divisions take as long as many multiplications.
			if c := cores(len(p), 8*len(p)); c == 1 {
				o.update(p, mean[i], square[i], grads[i], meanFix, squareFix)
			} else {
				cpu.Parallel(c, len(p), func(from, to int) {
					o.update(p[from:to], mean[i][from:to], square[i][from:to], grads[i][from:to], meanFix, squareFix)
				})
			}
		}
	}
}

// update takes a step for some of the params.
func (o Adam) update(params, mean, square, grads []float64, meanFix, squareFix float64) {
	for i, g := range grads {
		mean[i] = o.Beta1*mean[i] + (1-o.Beta1)*g
		square[i] = o.Beta2*square[i] + (1-o.Beta2)*g*g
		params[i] -= o.LearningRate * mean[i] * meanFix / (math.Sqrt(square[i]*squareFix) + o.Epsilon)
	}
}

// shrinkWeights takes the given fraction off every weight, but not off biases,
// which come after the weights of each layer.
func shrinkWeights(params [][]float64, fraction float64) {
	if fraction == 0 {
		return
	}
	for i := 0; i < len(params); i += 2 {
		for j := range params[i] {
			params[i][j] -= fraction * params[i][j]
		}
	}
}

func checkPositive(name string, v float64) error {
	if !(v > 0) || math.IsInf(v, 0) {
		return fmt.Errorf("%w: %s is %v, must be positive", ErrConfig, name, v)
	}
	return nil
}

func checkFraction(name string, v float64) error {
	if !(v >= 0 && v < 1) {
		return fmt.Errorf("%w: %s is %v, must be at least 0 and below 1", ErrConfig, name, v)
	}
	return nil
}

func checkWeightDecay(optimizer string, learningRate, decay float64) error {
	if !(decay >= 0) || math.IsInf(decay, 0) {
		return fmt.Errorf("%w: %s.WeightDecay is %v, must not be negative", ErrConfig, optimizer, decay)
	}
	if learningRate*decay >= 1 {
		return fmt.Errorf("%w: %s.LearningRate times WeightDecay is %v, must be below 1",
			ErrConfig, optimizer, learningRate*decay)
	}
	return nil
}
