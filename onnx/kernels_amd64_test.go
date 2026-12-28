//go:build !purego

package onnx

import (
	"fmt"
	"testing"

	"github.com/lnashier/gonet/internal/cpu"
)

// TestVersions repeats the tests that depend on the vector instructions with
// each kind that the processor has. The other tests use the best one only.
func TestVersions(t *testing.T) {
	defer func(vectors, wide bool) {
		useVectors = vectors
		setWide(wide)
	}(useVectors, useWide)
	t.Logf("the processor has AVX2: %v, AVX-512: %v", cpu.FMA, cpu.AVX512)
	for _, v := range []struct {
		name                  string
		vectors, wide, usable bool
	}{
		{"AVX-512", true, true, cpu.AVX512},
		{"AVX2", true, false, cpu.FMA},
		{"Go", false, false, true},
		{"Go with large tiles", false, true, true}, // the sizes of AVX-512, on every processor
	} {
		if !v.usable {
			continue
		}
		useVectors = v.vectors
		setWide(v.wide)
		t.Run(v.name, func(t *testing.T) {
			for name, test := range map[string]func(*testing.T){
				"MultiplyTile": TestMultiplyTile, "MatMul": TestMatMul, "PrepareWeights": TestPrepareWeights, "Fold": TestFold, "RunOnCores": TestRunOnCores,
				"Gelu": TestGeluList, "Sigmoid": TestSigmoidList, "Softmax": TestSoftmaxList, "Mish": TestMish,
				"MatMulInteger": TestMatMulInteger, "ConvInteger": TestConvInteger,
				"SumProducts": TestSumProducts, "SumRows": TestSumRows, "OnePoint": TestOnePoint, "Convolution": TestConvolution, "PreparedConvolution": TestPreparedConvolution, "KeepConvolution": TestKeepConvolution,
			} {
				t.Run(name, test)
			}
		})
	}
}

// BenchmarkVersions compares AVX-512 with AVX2, if the processor has both.
func BenchmarkVersions(b *testing.B) {
	if !cpu.AVX512 {
		b.Skip("the processor has no AVX-512")
	}
	defer setWide(true)
	for _, wide := range []bool{false, true} {
		setWide(wide)
		name := "AVX2"
		if wide {
			name = "AVX-512"
		}
		b.Run(name, func(b *testing.B) {
			b.Run("MatMul", BenchmarkMatMul)
			b.Run("Functions", BenchmarkFunctions)
			b.Run("Convolution", BenchmarkConvolution)
			b.Run("Images", BenchmarkImages)
		})
	}
	// Other depths of blocks for AVX-512.
	for _, depth := range []int{maxBlockDepth, 3 * maxBlockDepth / 4} {
		blockDepth = depth
		b.Run(fmt.Sprint("AVX-512, depth ", depth), func(b *testing.B) {
			b.Run("MatMul", BenchmarkMatMul)
			b.Run("Images", BenchmarkImages)
		})
	}
}
