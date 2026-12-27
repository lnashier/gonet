//go:build (arm64 || amd64) && !purego

package gonet

// sumRowsVector writes the four partial sums of each of 8 rows to parts, for the
// first n values. The rows are stride values apart, and n must be a positive
// multiple of 4.
//
//go:noescape
func sumRowsVector(parts *[vectorRows][4]float64, rows *float64, stride int, x *float64, n int)

// addFourVector is addFour for the first n values, where n must be a positive
// multiple of 4.
//
//go:noescape
func addFourVector(dst *float64, n int, scales *[4]float64, x0, x1, x2, x3 *float64)
