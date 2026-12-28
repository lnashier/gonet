//go:build !purego

package cpu

// AVX2 reports whether the processor and the operating system support AVX2. FMA
// reports whether they also support multiplying and adding in one step.
var AVX2, FMA = detect()

func detect() (avx2, fma bool) {
	const fmaBit, osxsave, avx = 1 << 12, 1 << 27, 1 << 28 // in ecx of leaf 1
	const avx2Bit = 1 << 5                                 // in ebx of leaf 7
	largest, _, _, _ := cpuid(0, 0)
	if largest < 7 {
		return false, false
	}
	_, _, ecx, _ := cpuid(1, 0)
	if ecx&osxsave == 0 || ecx&avx == 0 {
		return false, false
	}
	// The operating system must save the registers of 128 and 256 bits.
	if xgetbv()&6 != 6 {
		return false, false
	}
	_, ebx, _, _ := cpuid(7, 0)
	avx2 = ebx&avx2Bit != 0
	return avx2, avx2 && ecx&fmaBit != 0
}

func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)

func xgetbv() (eax uint32)
