//go:build (arm64 || amd64) && !purego

package onnx

// multiplyTileVector is multiplyTile for a depth of at least 1.
//
//go:noescape
func multiplyTileVector(dst *float32, stride int, a, b *float32, depth int)
