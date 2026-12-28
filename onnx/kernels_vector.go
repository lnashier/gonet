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
