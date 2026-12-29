package gonet

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// Confusion counts predictions: Confusion[a][p] is the number of samples of
// class a that were predicted as class p.
type Confusion [][]int

// NewConfusion counts how often each class was predicted as each other class.
// The classes are numbered from 0 to classes-1; Argmax gives the predicted
// class of a softmax output.
func NewConfusion(actual, predicted []int, classes int) (Confusion, error) {
	if classes <= 0 {
		return nil, fmt.Errorf("gonet: confusion: %w: classes is %d, must be positive", ErrConfig, classes)
	}
	if len(actual) != len(predicted) {
		return nil, fmt.Errorf("gonet: confusion: %w: got %d actual but %d predicted classes",
			ErrShape, len(actual), len(predicted))
	}
	c := make(Confusion, classes)
	for i := range c {
		c[i] = make([]int, classes)
	}
	for i, a := range actual {
		p := predicted[i]
		if a < 0 || a >= classes || p < 0 || p >= classes {
			return nil, fmt.Errorf("gonet: confusion: sample %d: %w: actual class %d, predicted %d, must be from 0 to %d",
				i, ErrValue, a, p, classes-1)
		}
		c[a][p]++
	}
	return c, nil
}

// NewBinaryConfusion counts the results of a yes/no prediction, where a score
// of at least threshold means yes. Class 1 is yes and class 0 is no, so
// Precision(1) and Recall(1) are the usual precision and recall.
func NewBinaryConfusion(actual []bool, scores []float64, threshold float64) (Confusion, error) {
	if err := checkScores(actual, scores); err != nil {
		return nil, fmt.Errorf("gonet: confusion: %w", err)
	}
	if !finite(threshold) {
		return nil, fmt.Errorf("gonet: confusion: %w: threshold is %v", ErrConfig, threshold)
	}
	c := Confusion{make([]int, 2), make([]int, 2)}
	for i, yes := range actual {
		a, p := 0, 0
		if yes {
			a = 1
		}
		if scores[i] >= threshold {
			p = 1
		}
		c[a][p]++
	}
	return c, nil
}

// Accuracy returns the share of samples that were predicted correctly, or 0
// without samples. It says little when one class is much more common than the
// others.
func (c Confusion) Accuracy() float64 {
	correct, total := 0, 0
	for a, row := range c {
		correct += row[a]
		for _, n := range row {
			total += n
		}
	}
	return share(correct, total)
}

// Precision returns the share of the samples predicted as class that really
// are of that class, or 0 if it was never predicted.
func (c Confusion) Precision(class int) float64 {
	predicted := 0
	for _, row := range c {
		predicted += row[class]
	}
	return share(c[class][class], predicted)
}

// Recall returns the share of the samples of class that were predicted as
// such, or 0 if there are none.
func (c Confusion) Recall(class int) float64 {
	actual := 0
	for _, n := range c[class] {
		actual += n
	}
	return share(c[class][class], actual)
}

// F1 returns the harmonic mean of Precision and Recall, which is high only if
// both are. It is 0 if both are 0.
func (c Confusion) F1(class int) float64 {
	p, r := c.Precision(class), c.Recall(class)
	if p+r == 0 {
		return 0
	}
	return 2 * p * r / (p + r)
}

func share(part, total int) float64 {
	if total == 0 {
		return 0
	}
	return float64(part) / float64(total)
}

// AveragePrecision measures how well scores put the samples that are true in
// actual before the others, without choosing a threshold. It is the average,
// over the true samples, of the precision when everything scored at least as
// high counts as yes. 1 is perfect; random scores give about the share of true
// samples. It suits data in which these are rare, such as fraud.
//
// It returns ErrValue if no sample is true, as the result is then undefined.
func AveragePrecision(actual []bool, scores []float64) (float64, error) {
	if err := checkScores(actual, scores); err != nil {
		return 0, fmt.Errorf("gonet: average precision: %w", err)
	}
	sum, found, seen := 0.0, 0, 0
	for yes, no := range steps(actual, scores) {
		found += yes
		seen += yes + no
		sum += float64(yes) * float64(found) / float64(seen)
	}
	if found == 0 {
		return 0, fmt.Errorf("gonet: average precision: %w: no sample is true", ErrValue)
	}
	return sum / float64(found), nil
}

// ROCAUC returns the area under the ROC curve: the chance that a random sample
// that is true in actual has a higher score than a random one that is not,
// where equal scores count half. 1 is perfect and 0.5 is as good as random.
// When true samples are rare, prefer AveragePrecision.
//
// It returns ErrValue if the samples are all true or all false, as the result
// is then undefined.
func ROCAUC(actual []bool, scores []float64) (float64, error) {
	if err := checkScores(actual, scores); err != nil {
		return 0, fmt.Errorf("gonet: ROC AUC: %w", err)
	}
	pairs, found, others := 0.0, 0, 0
	for yes, no := range steps(actual, scores) {
		// These false samples score below all true ones found before.
		pairs += float64(no) * (float64(found) + float64(yes)/2)
		found += yes
		others += no
	}
	if found == 0 || others == 0 {
		return 0, fmt.Errorf("gonet: ROC AUC: %w: needs both true and false samples", ErrValue)
	}
	return pairs / float64(found) / float64(others), nil
}

// steps goes through the samples from the highest score to the lowest. For
// each different score it yields how many samples are true and false.
func steps(actual []bool, scores []float64) func(yield func(yes, no int) bool) {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
	return func(yield func(yes, no int) bool) {
		for i := 0; i < len(order); {
			yes, no := 0, 0
			for score := scores[order[i]]; i < len(order) && scores[order[i]] == score; i++ {
				if actual[order[i]] {
					yes++
				} else {
					no++
				}
			}
			if !yield(yes, no) {
				return
			}
		}
	}
}

func checkScores(actual []bool, scores []float64) error {
	if len(actual) != len(scores) {
		return fmt.Errorf("%w: got %d actual values but %d scores", ErrShape, len(actual), len(scores))
	}
	for i, s := range scores {
		if !finite(s) {
			return fmt.Errorf("%w: score %d is %v", ErrValue, i, s)
		}
	}
	return nil
}

// MAE returns the mean absolute error: how far the predicted numbers are from
// the actual ones on average, in the same unit. For a network with several
// outputs, call it for each one.
func MAE(actual, predicted []float64) (float64, error) {
	if err := checkNumbers(actual, predicted); err != nil {
		return 0, fmt.Errorf("gonet: MAE: %w", err)
	}
	mean := 0.0
	for i, a := range actual {
		mean += (math.Abs(a-predicted[i]) - mean) / float64(i+1)
	}
	if !finite(mean) {
		return 0, fmt.Errorf("gonet: MAE: %w: the values are too large", ErrValue)
	}
	return mean, nil
}

// R2 returns the share of the variation in the actual numbers that the
// predicted ones explain. 1 is perfect, 0 is as good as always predicting the
// average, and worse predictions are negative. For a network with several
// outputs, call it for each one.
//
// It returns ErrValue if all actual numbers are the same, as the result is then
// undefined.
func R2(actual, predicted []float64) (float64, error) {
	if err := checkNumbers(actual, predicted); err != nil {
		return 0, fmt.Errorf("gonet: R2: %w", err)
	}
	if slices.Min(actual) == slices.Max(actual) {
		return 0, fmt.Errorf("gonet: R2: %w: all actual numbers are the same", ErrValue)
	}
	// Welford's method, as in Standardize.
	mean, variation, unexplained := 0.0, 0.0, 0.0
	for i, a := range actual {
		delta := a - mean
		mean += delta / float64(i+1)
		variation += delta * (a - mean)
		miss := a - predicted[i]
		unexplained += miss * miss
	}
	r2 := 1 - unexplained/variation
	if !finite(r2) || !finite(variation) {
		return 0, fmt.Errorf("gonet: R2: %w: the values are too large or too close together", ErrValue)
	}
	return r2, nil
}

func checkNumbers(actual, predicted []float64) error {
	if len(actual) != len(predicted) {
		return fmt.Errorf("%w: got %d actual but %d predicted numbers", ErrShape, len(actual), len(predicted))
	}
	if len(actual) == 0 {
		return fmt.Errorf("%w: no numbers", ErrShape)
	}
	for i, a := range actual {
		if !finite(a) || !finite(predicted[i]) {
			return fmt.Errorf("%w: sample %d: actual is %v, predicted %v", ErrValue, i, a, predicted[i])
		}
	}
	return nil
}
