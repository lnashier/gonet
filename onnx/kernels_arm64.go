//go:build !purego

package onnx

// lanes is how many values a vector register holds.
const lanes = 4

// The size of a tile. Its sums fill 24 of the 32 vector registers.
const tileRows, tileColumns = 8, 12

const maxTileRows, maxTileColumns = tileRows, tileColumns

// Every arm64 processor has the instructions that the kernel uses.
var useVectors = true
