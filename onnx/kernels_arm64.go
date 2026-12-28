//go:build !purego

package onnx

// lanes is how many values a vector register holds.
const lanes = 4

// The size of a tile. Its sums fill 24 of the 32 vector registers.
const tileRows, tileColumns = 8, 12

const maxTileRows, maxTileColumns = tileRows, tileColumns

const blockDepth = maxBlockDepth

// There is no faster way for tiles with few rows.
const partRows = 0

func multiplyPartVector(*float32, int, *float32, *float32, int) { panic("not available") }

// Every arm64 processor has the instructions that the kernel uses.
var useVectors = true
