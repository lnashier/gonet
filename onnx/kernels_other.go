//go:build !(arm64 || amd64) || purego

package onnx

const tileRows, tileColumns = 8, 12

const useVectors = false

func multiplyTileVector(*float32, int, *float32, *float32, int) { panic("not available") }
