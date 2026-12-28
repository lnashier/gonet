//go:build !purego

package onnx

import "github.com/lnashier/gonet/internal/cpu"

// lanes is how many values a vector register holds.
const lanes = 8

// The size of a tile. Its sums fill 12 of the 16 vector registers.
const tileRows, tileColumns = 6, 16

var useVectors = cpu.FMA
