//go:build !purego

package onnx

// The size of a tile. Its sums fill 24 of the 32 vector registers.
const tileRows, tileColumns = 8, 12

// Every arm64 processor has the instructions that the kernel uses.
var useVectors = true
