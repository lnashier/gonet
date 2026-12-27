package main

import (
	"cmp"
	"slices"
)

// byScore returns the indexes of scores, from the highest score to the lowest.
func byScore(scores []float64) []int {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
	return order
}

// averagePrecision goes through the transactions from the highest score to the
// lowest. Each time it finds frauds, it takes the share of frauds among
// everything seen so far; the result is the average of that over all frauds.
// It is 1 if all frauds come first, and about the share of frauds in the data
// for random scores. Equal scores count as one step, as in scikit-learn. It
// is 0 if there are no frauds.
func averagePrecision(scores []float64, frauds []bool) float64 {
	counts := make([]int, len(scores))
	for i := range counts {
		counts[i] = 1
	}
	return countedAveragePrecision(scores, frauds, byScore(scores), counts)
}

// countedAveragePrecision is averagePrecision for data in which transaction i
// occurs counts[i] times. The order must be the result of byScore.
func countedAveragePrecision(scores []float64, frauds []bool, order, counts []int) float64 {
	sum, found, seen := 0.0, 0, 0
	for start := 0; start < len(order); {
		end, before := start, found
		for end < len(order) && scores[order[end]] == scores[order[start]] {
			i := order[end]
			seen += counts[i]
			if frauds[i] {
				found += counts[i]
			}
			end++
		}
		if found > before {
			sum += float64(found-before) * float64(found) / float64(seen)
		}
		start = end
	}
	if found == 0 {
		return 0
	}
	return sum / float64(found)
}

// caught returns how many of the n transactions with the highest scores are
// frauds.
func caught(scores []float64, frauds []bool, n int) int {
	total := 0
	for _, i := range byScore(scores)[:min(n, len(scores))] {
		if frauds[i] {
			total++
		}
	}
	return total
}
