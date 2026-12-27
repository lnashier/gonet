//go:build !purego

package gonet

// Every arm64 processor has the instructions that the kernels use.
var useVectors = true
