//go:build !purego

package onnx

import "github.com/lnashier/gonet/internal/cpu"

// lanes is how many values a vector register of AVX2 holds. The functions for
// AVX-512, with 16, also take half of that.
const lanes = 8

var useVectors = cpu.FMA

// useWide says whether to use AVX-512. The assembly functions check it.
var useWide = false

// The size of a tile. Its sums fill 12 of the 16 vector registers of AVX2, or 24
// of the 32 of AVX-512.
var tileRows, tileColumns = 6, 16

const maxTileRows, maxTileColumns = 12, 32

func init() { setWide(cpu.AVX512) }

// setWide chooses between AVX-512 and AVX2. Weights that were prepared before
// cannot be used any more.
func setWide(wide bool) {
	useWide, tileRows, tileColumns = wide, 6, 16
	if wide {
		tileRows, tileColumns = maxTileRows, maxTileColumns
	}
}

// The following are the versions for AVX-512. The others go on to them.

//go:noescape
func multiplyTileWide(dst *float32, stride int, a, b *float32, depth int)

//go:noescape
func expWide(dst, src *float32, n int, offset float32) (sum float32)

//go:noescape
func geluWide(dst, src *float32, n int)

//go:noescape
func sigmoidWide(dst, src *float32, n int)

//go:noescape
func mishWide(dst, src *float32, n int)

//go:noescape
func sumProductsWide(dst, x *float32, n int, offsets *int, weights *float32, count int)
