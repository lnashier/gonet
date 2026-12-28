//go:build !purego

package onnx

import "github.com/lnashier/gonet/internal/cpu"

// The size of a tile, as for 32-bit numbers.
const dotRows, dotColumns = tileRows, tileColumns

var useDots = cpu.HasDotProducts()

// dotTileVector writes the tile for a strip of a and a strip of b, with the given
// number of groups, to dst. See dotAdjustment.
//
//go:noescape
func dotTileVector(dst *float32, stride int, a, b *uint8, groups int, t *dotAdjustment)

// sumFourVector writes four sums. Each adds up four values from -128 to 127 in
// each group. The groups are stride bytes apart.
//
//go:noescape
func sumFourVector(sums *int32, src *uint8, stride, groups int)

// interleaveVector turns rows with dotColumns bytes into a strip: four rows
// become a group. It changes the bits flip of each byte. It reads up to 16 bytes
// after the last row.
//
//go:noescape
func interleaveVector(dst, src *uint8, groups int, flip uint8)

const useQuantize = true

// quantizeVector is quantizeList for n values, a positive multiple of 16. For
// results from -128 to 127, zero must be 128 more, and flip 0x80.
//
//go:noescape
func quantizeVector(dst *uint8, src *float32, n int, scale float32, zero int32, flip uint8)

// rangeVector returns the smallest and largest of n values, a positive multiple
// of 16.
//
//go:noescape
func rangeVector(src *float32, n int) (low, high float32)
