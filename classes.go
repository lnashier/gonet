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
