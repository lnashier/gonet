//go:build !purego

#include "textflag.h"

// These are the versions for AVX-512, whose registers hold 16 values. The
// functions for lists take a multiple of 8, so the last step can be for 8 values.
// K1 says which ones to read and write.

// STEP multiplies sum by x and adds value i of functionConstants, at R8.
#define STEP(i, x, sum) \
	VFMADD213PS.BCST (i*4)(R8), x, sum

// EXP replaces Z0 by e^Z0, by way of 2^Z1 and a polynomial for the rest. It
// needs the first three constants in Z12 to Z14 and 1 in Z11.
#define EXP \
	VMULPS       Z12, Z0, Z1 \
	VRNDSCALEPS  $0, Z1, Z1 \
	VCVTPS2DQ    Z1, Z2 \
	VFNMADD231PS Z13, Z1, Z0 \
	VFNMADD231PS Z14, Z1, Z0 \
	VBROADCASTSS 12(R8), Z3 \
	STEP(4, Z0, Z3) \
	STEP(5, Z0, Z3) \
	STEP(6, Z0, Z3) \
	STEP(7, Z0, Z3) \
	VFMADD213PS  Z11, Z0, Z3 \
	VFMADD213PS  Z11, Z0, Z3 \
	VPSLLD       $23, Z2, Z2 \
	VPADDD       Z11, Z2, Z2 \
	VMULPS       Z2, Z3, Z0

// START reads the arguments of a function for lists.
#define START \
	MOVQ         dst+0(FP), DI \
	MOVQ         src+8(FP), SI \
	MOVQ         n+16(FP), CX \
	LEAQ         ·functionConstants(SB), R8 \
	VBROADCASTSS 0(R8), Z12 \
	VBROADCASTSS 4(R8), Z13 \
	VBROADCASTSS 8(R8), Z14 \
	VBROADCASTSS 32(R8), Z11 \
	MOVL         $0xFFFF, AX \
	KMOVW        AX, K1

// CHECK sets K1 for the last 8 values, if there are no more.
#define CHECK \
	CMPQ  CX, $16 \
	JGE   whole \
	MOVL  $0xFF, AX \
	KMOVW AX, K1

// NEXT moves on to the next values.
#define NEXT \
	ADDQ $64, SI \
	ADDQ $64, DI \
	SUBQ $16, CX \
	JGT  loop

// ROW adds the products of one value of a and 32 values of b, in Z0 and Z1, to
// the sums of a row.
#define ROW(value, first, second) \
	VFMADD231PS.BCST value, Z0, first \
	VFMADD231PS.BCST value, Z1, second

// ADDROW adds the sums of a row to dst, and moves on to the next row.
#define ADDROW(first, second) \
	VADDPS  (DI), first, first \
	VADDPS  64(DI), second, second \
	VMOVUPS first, (DI) \
	VMOVUPS second, 64(DI) \
	ADDQ    DX, DI

// func multiplyTileWide(dst *float32, stride int, a, b *float32, depth int)
TEXT ·multiplyTileWide(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ stride+8(FP), DX
	MOVQ a+16(FP), SI
	MOVQ b+24(FP), BX
	MOVQ depth+32(FP), CX
	SHLQ $2, DX

	// Z8 to Z31 are the sums, two for each of 12 rows.
	VPXORD Z8, Z8, Z8
	VPXORD Z9, Z9, Z9
	VPXORD Z10, Z10, Z10
	VPXORD Z11, Z11, Z11
	VPXORD Z12, Z12, Z12
	VPXORD Z13, Z13, Z13
	VPXORD Z14, Z14, Z14
	VPXORD Z15, Z15, Z15
	VPXORD Z16, Z16, Z16
	VPXORD Z17, Z17, Z17
	VPXORD Z18, Z18, Z18
	VPXORD Z19, Z19, Z19
	VPXORD Z20, Z20, Z20
	VPXORD Z21, Z21, Z21
	VPXORD Z22, Z22, Z22
	VPXORD Z23, Z23, Z23
	VPXORD Z24, Z24, Z24
	VPXORD Z25, Z25, Z25
	VPXORD Z26, Z26, Z26
	VPXORD Z27, Z27, Z27
	VPXORD Z28, Z28, Z28
	VPXORD Z29, Z29, Z29
	VPXORD Z30, Z30, Z30
	VPXORD Z31, Z31, Z31

loop:
	VMOVUPS (BX), Z0
	VMOVUPS 64(BX), Z1
	ROW((SI), Z8, Z9)
	ROW(4(SI), Z10, Z11)
	ROW(8(SI), Z12, Z13)
	ROW(12(SI), Z14, Z15)
	ROW(16(SI), Z16, Z17)
	ROW(20(SI), Z18, Z19)
	ROW(24(SI), Z20, Z21)
	ROW(28(SI), Z22, Z23)
	ROW(32(SI), Z24, Z25)
	ROW(36(SI), Z26, Z27)
	ROW(40(SI), Z28, Z29)
	ROW(44(SI), Z30, Z31)
	ADDQ $128, BX
	ADDQ $48, SI
	DECQ CX
	JNZ  loop

	ADDROW(Z8, Z9)
	ADDROW(Z10, Z11)
	ADDROW(Z12, Z13)
	ADDROW(Z14, Z15)
	ADDROW(Z16, Z17)
	ADDROW(Z18, Z19)
	ADDROW(Z20, Z21)
	ADDROW(Z22, Z23)
	ADDROW(Z24, Z25)
	ADDROW(Z26, Z27)
	ADDROW(Z28, Z29)
	ADDROW(Z30, Z31)
	VZEROUPPER
	RET

// func expWide(dst, src *float32, n int, offset float32) (sum float32)
TEXT ·expWide(SB), NOSPLIT, $0-36
	START
	VBROADCASTSS offset+24(FP), Z8
	VBROADCASTSS 36(R8), Z10
	VPXORD       Z9, Z9, Z9

loop:
	CHECK

whole:
	VMOVUPS.Z (SI), K1, Z0
	VSUBPS    Z8, Z0, Z0
	VMAXPS    Z0, Z10, Z0 // keeps Z0 if it is not a number
	EXP
	VMOVUPS   Z0, K1, (DI)
	VADDPS    Z0, Z9, K1, Z9
	NEXT

	VEXTRACTF64X4 $1, Z9, Y0
	VADDPS        Y0, Y9, Y9
	VEXTRACTF128  $1, Y9, X0
	VADDPS        X0, X9, X9
	VHADDPS       X9, X9, X9
	VHADDPS       X9, X9, X9
	VMOVSS        X9, sum+32(FP)
	VZEROUPPER
	RET

// func geluWide(dst, src *float32, n int)
TEXT ·geluWide(SB), NOSPLIT, $0-24
	START
	VBROADCASTSS 40(R8), Z10
	VBROADCASTSS 84(R8), Z9
	VPTERNLOGD   $0xFF, Z8, Z8, Z8
	VPSRLD       $1, Z8, Z8 // all bits but the sign
	VPXORD       Z5, Z5, Z5

loop:
	CHECK

whole:
	// Z6 is x and Z7 is |x|, up to the limit.
	VMOVUPS.Z (SI), K1, Z6
	VPANDD    Z8, Z6, Z7
	VMINPS    Z7, Z10, Z7 // keeps Z7 if it is not a number

	// The exponent, a polynomial of Z7 without a constant part, to Z0.
	VBROADCASTSS 44(R8), Z0
	STEP(12, Z7, Z0)
	STEP(13, Z7, Z0)
	STEP(14, Z7, Z0)
	STEP(15, Z7, Z0)
	STEP(16, Z7, Z0)
	STEP(17, Z7, Z0)
	STEP(18, Z7, Z0)
	STEP(19, Z7, Z0)
	STEP(20, Z7, Z0)
	VMULPS Z7, Z0, Z0
	EXP

	// max(x, 0) - |x|/2 * Z0
	VMAXPS       Z5, Z6, Z6
	VMULPS       Z7, Z0, Z0
	VFNMADD231PS Z9, Z0, Z6
	VMOVUPS      Z6, K1, (DI)
	NEXT
	VZEROUPPER
	RET

// func sigmoidWide(dst, src *float32, n int)
TEXT ·sigmoidWide(SB), NOSPLIT, $0-24
	START
	VBROADCASTSS 36(R8), Z10
	VPTERNLOGD   $0xFF, Z8, Z8, Z8
	VPSLLD       $31, Z8, Z8 // only the sign

loop:
	CHECK

whole:
	// Z6 is x, Z0 is e^-|x|, and K2 says which x are negative.
	VMOVUPS.Z (SI), K1, Z6
	VPTESTMD  Z8, Z6, K2
	VPORD     Z8, Z6, Z0
	VMAXPS    Z0, Z10, Z0 // keeps Z0 if it is not a number
	EXP

	// 1 / (1+Z0), or Z0 / (1+Z0) if x is negative.
	VADDPS    Z11, Z0, Z1
	VBLENDMPS Z0, Z11, K2, Z5
	VDIVPS    Z1, Z5, Z0
	VMOVUPS   Z0, K1, (DI)
	NEXT
	VZEROUPPER
	RET

// func mishWide(dst, src *float32, n int)
TEXT ·mishWide(SB), NOSPLIT, $0-24
	START
	VBROADCASTSS 36(R8), Z10
	VPTERNLOGD   $0xFF, Z8, Z8, Z8
	VPSLLD       $31, Z8, Z8 // only the sign
	VADDPS       Z11, Z11, Z9 // 2

loop:
	CHECK

whole:
	// Z6 is x, Z0 is e^-|x|, and K2 says which x are negative.
	VMOVUPS.Z (SI), K1, Z6
	VPTESTMD  Z8, Z6, K2
	VPORD     Z8, Z6, Z0
	VMAXPS    Z0, Z10, Z0 // keeps Z0 if it is not a number
	EXP

	// With e = Z0, tanh(ln(1 + e^x)) is Z2 / (Z2+Z3), where Z2 is 1 + 2e and Z3
	// is 2e², or for a negative x, Z2 is e² + 2e and Z3 is 2.
	VADDPS      Z0, Z0, Z1
	VADDPS      Z11, Z1, Z2
	VMULPS      Z0, Z1, Z3
	VFMADD231PS Z0, Z0, Z1
	VBLENDMPS   Z1, Z2, K2, Z2
	VBLENDMPS   Z9, Z3, K2, Z3
	VADDPS      Z2, Z3, Z3
	VDIVPS      Z3, Z2, Z2
	VMULPS      Z6, Z2, Z0
	VMOVUPS     Z0, K1, (DI)
	NEXT
	VZEROUPPER
	RET

// func sumProductsWide(dst, x *float32, n int, offsets *int, weights *float32, count int)
TEXT ·sumProductsWide(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ n+16(FP), CX
	MOVQ offsets+24(FP), BX
	MOVQ weights+32(FP), DX
	MOVQ count+40(FP), R8
	CMPQ CX, $64
	JLT  rest

loop:
	// 64 values at a time, which the processor can add independently.
	VMOVUPS (DI), Z0
	VMOVUPS 64(DI), Z1
	VMOVUPS 128(DI), Z2
	VMOVUPS 192(DI), Z3
	XORQ    AX, AX

point:
	MOVQ         (BX)(AX*8), R9
	LEAQ         (SI)(R9*4), R9
	VBROADCASTSS (DX)(AX*4), Z4
	VFMADD231PS  (R9), Z4, Z0
	VFMADD231PS  64(R9), Z4, Z1
	VFMADD231PS  128(R9), Z4, Z2
	VFMADD231PS  192(R9), Z4, Z3
	INCQ         AX
	CMPQ         AX, R8
	JLT          point

	VMOVUPS Z0, (DI)
	VMOVUPS Z1, 64(DI)
	VMOVUPS Z2, 128(DI)
	VMOVUPS Z3, 192(DI)
	ADDQ    $256, DI
	ADDQ    $256, SI
	SUBQ    $64, CX
	CMPQ    CX, $64
	JGE     loop

rest:
	TESTQ CX, CX
	JZ    done
	VMOVUPS (DI), Z0
	XORQ    AX, AX

restPoint:
	MOVQ         (BX)(AX*8), R9
	LEAQ         (SI)(R9*4), R9
	VBROADCASTSS (DX)(AX*4), Z4
	VFMADD231PS  (R9), Z4, Z0
	INCQ         AX
	CMPQ         AX, R8
	JLT          restPoint

	VMOVUPS Z0, (DI)
	ADDQ    $64, DI
	ADDQ    $64, SI
	SUBQ    $16, CX
	JMP     rest

done:
	VZEROUPPER
	RET
