package gonet

import "fmt"

// OneHot returns the target for a sample of the given class: a list of zeros
// with a 1 at index class. It panics if class is not from 0 to classes-1.
func OneHot(class, classes int) []float64 {
	if class < 0 || class >= classes {
		panic(fmt.Sprintf("gonet: OneHot: class %d is out of range for %d classes", class, classes))
	}
	target := make([]float64, classes)
	target[class] = 1
	return target
}

// Argmax returns the index of the largest value, which is the predicted class
// when values is the output of a softmax network. It returns the first one if
// several are equal, and -1 if values is empty.
func Argmax(values []float64) int {
	largest := -1
	for i, v := range values {
		if largest < 0 || v > values[largest] {
			largest = i
		}
	}
	return largest
}

// BalancedWeights returns weights for Dataset.Weights that let all classes count
// the same in total, however rare they are. The targets must be a single 0 or 1
// per sample, or the result of OneHot.
//
// This makes the network pay more attention to rare classes, but its outputs
// then overestimate their probabilities. When a class is very rare, such weights
// can also make the network worse at telling classes apart, so compare the result
// with training without weights.
func BalancedWeights(targets [][]float64) ([]float64, error) {
	if len(targets) == 0 {
		return nil, fmt.Errorf("gonet: balanced weights: %w: no targets", ErrShape)
	}
	counts := map[int]int{}
	classes := make([]int, len(targets))
	for i, target := range targets {
		if len(target) == 0 || len(target) != len(targets[0]) {
			return nil, fmt.Errorf("gonet: balanced weights: target %d: %w: got %d values, want %d",
				i, ErrShape, len(target), max(1, len(targets[0])))
		}
		class, ok := classOf(target)
		if !ok {
			return nil, fmt.Errorf("gonet: balanced weights: target %d: %w: %v is not a class", i, ErrValue, target)
		}
		classes[i] = class
		counts[class]++
	}
	weights := make([]float64, len(targets))
	for i, class := range classes {
		weights[i] = float64(len(targets)) / float64(len(counts)*counts[class])
	}
	return weights, nil
}

// classOf returns the class of a target that is a single 0 or 1, or a list of
// zeros with one 1.
func classOf(target []float64) (class int, ok bool) {
	ones := 0
	for i, v := range target {
		switch v {
		case 0:
		case 1:
			class = i
			ones++
		default:
			return 0, false
		}
	}
	if len(target) == 1 {
		return ones, true
	}
	return class, ones == 1
}
