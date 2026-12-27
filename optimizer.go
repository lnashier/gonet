package gonet

import (
	"fmt"
	"math"
)

// Optimizer decides how training changes the weights. SGD and Adam implement
// it; other packages cannot.
type Optimizer interface {
	check() error
	// start returns a function that updates params from their gradients. It is
	// called once per batch and keeps the optimizer's state between calls.
	start(params [][]float64) (step func(grads [][]float64))
}

// SGD is stochastic gradient descent.
type SGD struct {
	LearningRate float64 // required
	Momentum     float64 // from 0 up to, but not including, 1; 0 is off
}

func (o SGD) check() error {
	if err := checkPositive("SGD.LearningRate", o.LearningRate); err != nil {
		return err
	}
	return checkDecay("SGD.Momentum", o.Momentum)
}

func (o SGD) start(params [][]float64) func([][]float64) {
	if o.Momentum == 0 {
		return func(grads [][]float64) {
			for i, p := range params {
				addScaled(p, -o.LearningRate, grads[i])
			}
		}
	}
	velocity := zerosLike(params)
	return func(grads [][]float64) {
		for i, p := range params {
			v := velocity[i]
			for j, g := range grads[i] {
				v[j] = o.Momentum*v[j] + g
				p[j] -= o.LearningRate * v[j]
			}
		}
	}
}

// Adam adapts the step size of each weight. Fields that are zero use the usual
// defaults.
type Adam struct {
	LearningRate float64 // default 0.001
	Beta1        float64 // default 0.9
	Beta2        float64 // default 0.999
	Epsilon      float64 // default 1e-8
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
	if err := checkDecay("Adam.Beta1", o.Beta1); err != nil {
		return err
	}
	if err := checkDecay("Adam.Beta2", o.Beta2); err != nil {
		return err
	}
	return checkPositive("Adam.Epsilon", o.Epsilon)
}

func (o Adam) start(params [][]float64) func([][]float64) {
	o = o.withDefaults()
	// Running averages of the gradients and of their squares.
	mean, square := zerosLike(params), zerosLike(params)
	steps := 0.0
	return func(grads [][]float64) {
		// The averages start at zero; these corrections make up for it.
		steps++
		meanFix := 1 / (1 - math.Pow(o.Beta1, steps))
		squareFix := 1 / (1 - math.Pow(o.Beta2, steps))
		for i, p := range params {
			m, s := mean[i], square[i]
			for j, g := range grads[i] {
				m[j] = o.Beta1*m[j] + (1-o.Beta1)*g
				s[j] = o.Beta2*s[j] + (1-o.Beta2)*g*g
				p[j] -= o.LearningRate * m[j] * meanFix / (math.Sqrt(s[j]*squareFix) + o.Epsilon)
			}
		}
	}
}

func checkPositive(name string, v float64) error {
	if !(v > 0) || math.IsInf(v, 0) {
		return fmt.Errorf("%w: %s is %v, must be positive", ErrConfig, name, v)
	}
	return nil
}

func checkDecay(name string, v float64) error {
	if !(v >= 0 && v < 1) {
		return fmt.Errorf("%w: %s is %v, must be at least 0 and below 1", ErrConfig, name, v)
	}
	return nil
}
