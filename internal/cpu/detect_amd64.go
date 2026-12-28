//go:build !purego

package cpu

// AVX2 reports whether the processor and the operating system support AVX2. FMA
// reports whether they also support multiplying and adding in one step, and
// AVX512 whether they also have registers of 512 bits, with the instructions
// that all server processors with them have had since 2017.
var AVX2, FMA, AVX512 = detect()

func detect() (avx2, fma, avx512 bool) {
	const fmaBit, osxsave, avx = 1 << 12, 1 << 27, 1 << 28          // in ecx of leaf 1
	const avx2Bit, wideBits = 1 << 5, 1<<16 | 1<<17 | 1<<30 | 1<<31 // in ebx of leaf 7; the parts F, DQ, BW and VL
	largest, _, _, _ := cpuid(0, 0)
	if largest < 7 {
		return false, false, false
	}
	_, _, ecx, _ := cpuid(1, 0)
	if ecx&osxsave == 0 || ecx&avx == 0 {
		return false, false, false
	}
	// The operating system must save the registers of 128 and 256 bits.
	saved := xgetbv()
	if saved&6 != 6 {
		return false, false, false
	}
	_, ebx, _, _ := cpuid(7, 0)
	avx2 = ebx&avx2Bit != 0
	fma = avx2 && ecx&fmaBit != 0
	// For those of 512 bits, it must also save the masks and the 16 more.
	return avx2, fma, fma && ebx&wideBits == wideBits && saved&0xe6 == 0xe6
}

func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)

func xgetbv() (eax uint32)
