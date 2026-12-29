package gonet

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

// Split shuffles a copy of samples and divides it into three parts: one to train
// on, one for validation while you choose settings, and one to test the final
// network. Shares are between 0 and 1, and the rest is for training. A share of 0
// gives an empty part.
//
// The same seed and number of samples always give the same split, so a network
// that you saved is never tested on samples it was trained on. For that reason
// the seed is required: 0 returns ErrConfig.
//
// Do not use Split if samples have dates. Sort them instead, and test on the
// newest, as the network will be used on newer ones too. If several samples
// belong together, such as the orders of one customer, split the customers.
func Split[T any](samples []T, validationShare, testShare float64, seed uint64) (training, validation, test []T, err error) {
	fail := func(kind error, format string, args ...any) ([]T, []T, []T, error) {
		return nil, nil, nil, fmt.Errorf("gonet: split: %w: %s", kind, fmt.Sprintf(format, args...))
	}
	if !(validationShare >= 0) || !(testShare >= 0) || !(validationShare+testShare < 1) {
		return fail(ErrConfig, "shares are %v and %v, must not be negative and must leave some for training", validationShare, testShare)
	}
	if seed == 0 {
		return fail(ErrConfig, "the seed is 0; choose another number, and keep it for this data")
	}
	n := float64(len(samples))
	validations, tests := int(math.Round(n*validationShare)), int(math.Round(n*testShare))
	trainings := len(samples) - validations - tests
	if trainings <= 0 || validations == 0 && validationShare > 0 || tests == 0 && testShare > 0 {
		return fail(ErrShape, "%d samples are too few for these shares", len(samples))
	}

	shuffled := slices.Clone(samples)
	rand.New(rand.NewPCG(seed, 2)).Shuffle(len(shuffled), func(i, j int) {
		shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
	})
	// Clip them, so that appending to one part does not overwrite the next.
	first, second := trainings, trainings+validations
	return shuffled[:first:first], shuffled[first:second:second], slices.Clip(shuffled[second:]), nil
}
