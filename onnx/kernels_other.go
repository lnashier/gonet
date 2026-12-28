//go:build !(arm64 || amd64) || purego

package onnx

const lanes = 4 // how many values a vector register holds

const tileRows, tileColumns = 8, 12

const maxTileRows, maxTileColumns = tileRows, tileColumns

const blockDepth = maxBlockDepth

// There is no faster way for tiles with few rows.
const partRows = 0

func multiplyPartVector(*float32, int, *float32, *float32, int) { panic("not available") }

const useVectors = false

func multiplyTileVector(*float32, int, *float32, *float32, int) { panic("not available") }

func expVector(dst, src *float32, n int, offset float32) float32 { panic("not available") }

func geluVector(dst, src *float32, n int) { panic("not available") }

func sumProductsVector(*float32, *float32, int, *int, *float32, int, float32) { panic("not available") }

func limitVector(dst, x *float32, n int, low, high float32) { panic("not available") }

func sigmoidVector(dst, src *float32, n int) { panic("not available") }

func mishVector(dst, src *float32, n int) { panic("not available") }

func splitVector(a, b, src *float32, n int) { panic("not available") }

func sumRowsVector(*float32, *float32, int, int, int, *int, *float32, int, float32) {
	panic("not available")
}

func sumVector(*float32, int) float64 { panic("not available") }

func squaresVector(*float32, int, float64) float64 { panic("not available") }

func scaleVector(dst, x *float32, n int, minus, factor float32) { panic("not available") }

func maxVector(*float32, int) float32 { panic("not available") }

func addVector(dst, a, b *float32, n int) { panic("not available") }

func subtractVector(dst, a, b *float32, n int) { panic("not available") }

func multiplyVector(dst, a, b *float32, n int) { panic("not available") }

func divideVector(dst, a, b *float32, n int) { panic("not available") }
