//go:build !purego

package onnx

import "github.com/lnashier/gonet/internal/cpu"

// The size of a tile. Its sums fill 12 of the 16 vector registers.
const tileRows, tileColumns = 6, 16

var useVectors = cpu.FMA
