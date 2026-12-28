//go:build (arm64 || amd64) && !purego

package onnx

// multiplyTileVector is multiplyTile for a depth of at least 1.
//
//go:noescape
func multiplyTileVector(dst *float32, stride int, a, b *float32, depth int)

// expVector writes e^(x-offset) for each of n values to dst, which may be src,
// and returns their sum. n must be a positive multiple of lanes, and no value
// may be larger than offset.
//
//go:noescape
func expVector(dst, src *float32, n int, offset float32) (sum float32)

// geluVector is geluList for n values, a positive multiple of lanes.
//
//go:noescape
func geluVector(dst, src *float32, n int)

// sumProductsVector is sumProducts for n values, a positive multiple of
// imageLanes, and count products, at least 1.
//
//go:noescape
func sumProductsVector(dst, x *float32, n int, offsets *int, weights *float32, count int, start float32)

// limitVector is limitList for n values, a positive multiple of imageLanes.
//
//go:noescape
func limitVector(dst, x *float32, n int, low, high float32)

// sigmoidVector is sigmoidList for n values, a positive multiple of lanes.
//
//go:noescape
func sigmoidVector(dst, src *float32, n int)

// mishVector is mishList for n values, a positive multiple of lanes.
//
//go:noescape
func mishVector(dst, src *float32, n int)

// splitVector is splitPairs for n pairs, a positive multiple of 8.
//
//go:noescape
func splitVector(a, b, src *float32, n int)

// sumRowsVector is sumProductsVector for four rows at once, each with n values.
// Rows of the result are width values apart, and those of x are step. Values
// after a row can change, but not those that belong to the next ones.
//
//go:noescape
func sumRowsVector(dst, x *float32, n, width, step int, offsets *int, weights *float32, count int, start float32)

// The following take lists with n values, a positive multiple of listLanes.

// sumVector returns the sum.
//
//go:noescape
func sumVector(x *float32, n int) (sum float64)

// squaresVector returns the sum of (x-mean)².
//
//go:noescape
func squaresVector(x *float32, n int, mean float64) (sum float64)

// scaleVector writes (x-minus) * factor to dst, which may be x.
//
//go:noescape
func scaleVector(dst, x *float32, n int, minus, factor float32)

// maxVector returns the largest value, or NaN if there is one.
//
//go:noescape
func maxVector(x *float32, n int) float32

// The last four are addLists and so on. dst may be a or b.

//go:noescape
func addVector(dst, a, b *float32, n int)

//go:noescape
func subtractVector(dst, a, b *float32, n int)

//go:noescape
func multiplyVector(dst, a, b *float32, n int)

//go:noescape
func divideVector(dst, a, b *float32, n int)
