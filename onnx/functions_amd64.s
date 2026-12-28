//go:build !purego

#include "textflag.h"

// STEP multiplies sum by x and adds value i of functionConstants, at R8.
#define STEP(i, x, sum) \
	VBROADCASTSS (i*4)(R8), Y15 \
	VFMADD213PS  Y15, x, sum

// EXP replaces Y0 by e^Y0, by way of 2^Y1 and a polynomial for the rest. It
// needs the first three constants in Y12 to Y14 and 1 in Y11.
#define EXP \
	VMULPS       Y12, Y0, Y1 \
	VROUNDPS     $0, Y1, Y1 \
	VCVTPS2DQ    Y1, Y2 \
	VFNMADD231PS Y13, Y1, Y0 \
	VFNMADD231PS Y14, Y1, Y0 \
	VBROADCASTSS 12(R8), Y3 \
	STEP(4, Y0, Y3) \
	STEP(5, Y0, Y3) \
	STEP(6, Y0, Y3) \
	STEP(7, Y0, Y3) \
	VFMADD213PS  Y11, Y0, Y3 \
	VFMADD213PS  Y11, Y0, Y3 \
	VPSLLD       $23, Y2, Y2 \
	VPADDD       Y11, Y2, Y2 \
	VMULPS       Y2, Y3, Y0

#define CONSTANTS \
	LEAQ         ·functionConstants(SB), R8 \
	VBROADCASTSS 0(R8), Y12 \
	VBROADCASTSS 4(R8), Y13 \
	VBROADCASTSS 8(R8), Y14 \
	VBROADCASTSS 32(R8), Y11

// func expVector(dst, src *float32, n int, offset float32) (sum float32)
TEXT ·expVector(SB), NOSPLIT, $0-36
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·expWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS offset+24(FP), Y8
	CONSTANTS
	VBROADCASTSS 36(R8), Y10
	VXORPS Y9, Y9, Y9

loop:
	VMOVUPS (SI), Y0
	VSUBPS  Y8, Y0, Y0
	VMAXPS  Y0, Y10, Y0 // keeps Y0 if it is not a number
	EXP
	VMOVUPS Y0, (DI)
	VADDPS  Y0, Y9, Y9
	ADDQ    $32, SI
	ADDQ    $32, DI
	SUBQ    $8, CX
	JNZ     loop

	VEXTRACTF128 $1, Y9, X0
	VADDPS       X0, X9, X9
	VHADDPS      X9, X9, X9
	VHADDPS      X9, X9, X9
	VMOVSS       X9, sum+32(FP)
	VZEROUPPER
	RET

// func geluVector(dst, src *float32, n int)
TEXT ·geluVector(SB), NOSPLIT, $0-24
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·geluWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	CONSTANTS
	VBROADCASTSS 40(R8), Y10
	VBROADCASTSS 84(R8), Y9
	VPCMPEQD Y8, Y8, Y8
	VPSRLD   $1, Y8, Y8 // all bits but the sign
	VXORPS   Y5, Y5, Y5

loop:
	// Y6 is x and Y7 is |x|, up to the limit.
	VMOVUPS (SI), Y6
	VANDPS  Y8, Y6, Y7
	VMINPS  Y7, Y10, Y7 // keeps Y7 if it is not a number

	// The exponent, a polynomial of Y7 without a constant part, to Y0.
	VBROADCASTSS 44(R8), Y0
	STEP(12, Y7, Y0)
	STEP(13, Y7, Y0)
	STEP(14, Y7, Y0)
	STEP(15, Y7, Y0)
	STEP(16, Y7, Y0)
	STEP(17, Y7, Y0)
	STEP(18, Y7, Y0)
	STEP(19, Y7, Y0)
	STEP(20, Y7, Y0)
	VMULPS Y7, Y0, Y0
	EXP

	// max(x, 0) - |x|/2 * Y0
	VMAXPS       Y5, Y6, Y6
	VMULPS       Y7, Y0, Y0
	VFNMADD231PS Y9, Y0, Y6
	VMOVUPS      Y6, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
	JNZ  loop
	VZEROUPPER
	RET

// func sigmoidVector(dst, src *float32, n int)
TEXT ·sigmoidVector(SB), NOSPLIT, $0-24
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·sigmoidWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	CONSTANTS
	VBROADCASTSS 36(R8), Y10
	VPCMPEQD Y8, Y8, Y8
	VPSLLD   $31, Y8, Y8 // only the sign

loop:
	// Y6 is x, and Y0 is e^-|x|.
	VMOVUPS (SI), Y6
	VORPS   Y8, Y6, Y0
	VMAXPS  Y0, Y10, Y0 // keeps Y0 if it is not a number
	EXP

	// 1 / (1+Y0), or Y0 / (1+Y0) if x is negative.
	VADDPS    Y11, Y0, Y1
	VBLENDVPS Y6, Y0, Y11, Y5
	VDIVPS    Y1, Y5, Y0
	VMOVUPS   Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
	JNZ  loop
	VZEROUPPER
	RET

// func mishVector(dst, src *float32, n int)
TEXT ·mishVector(SB), NOSPLIT, $0-24
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·mishWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ n+16(FP), CX
	CONSTANTS
	VBROADCASTSS 36(R8), Y10
	VPCMPEQD Y8, Y8, Y8
	VPSLLD   $31, Y8, Y8 // only the sign
	VADDPS   Y11, Y11, Y9 // 2

loop:
	// Y6 is x, and Y0 is e^-|x|.
	VMOVUPS (SI), Y6
	VORPS   Y8, Y6, Y0
	VMAXPS  Y0, Y10, Y0 // keeps Y0 if it is not a number
	EXP

	// With e = Y0, tanh(ln(1 + e^x)) is Y2 / (Y2+Y3), where Y2 is 1 + 2e and Y3
	// is 2e², or for a negative x, Y2 is e² + 2e and Y3 is 2.
	VADDPS      Y0, Y0, Y1
	VADDPS      Y11, Y1, Y2
	VMULPS      Y0, Y1, Y3
	VFMADD231PS Y0, Y0, Y1
	VBLENDVPS   Y6, Y1, Y2, Y2
	VBLENDVPS   Y6, Y9, Y3, Y3
	VADDPS      Y2, Y3, Y3
	VDIVPS      Y3, Y2, Y2
	VMULPS      Y6, Y2, Y0
	VMOVUPS     Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
	JNZ  loop
	VZEROUPPER
	RET
