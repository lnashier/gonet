//go:build !purego

package gonet

var useVectors = hasAVX2()

// hasAVX2 reports whether the processor and the operating system support AVX2.
func hasAVX2() bool {
	const osxsave, avx = 1 << 27, 1 << 28 // in ecx of leaf 1
	const avx2 = 1 << 5                   // in ebx of leaf 7
	largest, _, _, _ := cpuid(0, 0)
	if largest < 7 {
		return false
	}
	if _, _, ecx, _ := cpuid(1, 0); ecx&osxsave == 0 || ecx&avx == 0 {
		return false
	}
	// The operating system must save the registers of 128 and 256 bits.
	if xgetbv()&6 != 6 {
		return false
	}
	_, ebx, _, _ := cpuid(7, 0)
	return ebx&avx2 != 0
}

func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)

func xgetbv() (eax uint32)
