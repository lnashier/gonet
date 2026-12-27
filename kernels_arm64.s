//go:build !purego

#include "textflag.h"

// ROW adds the products of four values of a row, at pointer p, and of x, in V18
// and V19, to the row's partial sums in a and b.
#define ROW(p, a, b) \
	VLD1.P 32(p), [V16.D2, V17.D2] \
	VFMLA  V18.D2, V16.D2, a.D2 \
	VFMLA  V19.D2, V17.D2, b.D2

// func sumRowsVector(parts *[8][4]float64, rows *float64, stride int, x *float64, n int)
TEXT ·sumRowsVector(SB), NOSPLIT, $0-40
	MOVD parts+0(FP), R0
	MOVD rows+8(FP), R1
	MOVD stride+16(FP), R2
	MOVD x+24(FP), R3
	MOVD n+32(FP), R4
	LSL  $3, R2, R2

	// R1 and R5 to R11 point to the rows.
	ADD R2, R1, R5
	ADD R2, R5, R6
	ADD R2, R6, R7
	ADD R2, R7, R8
	ADD R2, R8, R9
	ADD R2, R9, R10
	ADD R2, R10, R11

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

loop:
	VLD1.P 32(R3), [V18.D2, V19.D2]
	ROW(R1, V0, V1)
	ROW(R5, V2, V3)
	ROW(R6, V4, V5)
	ROW(R7, V6, V7)
	ROW(R8, V8, V9)
	ROW(R9, V10, V11)
	ROW(R10, V12, V13)
	ROW(R11, V14, V15)
	SUBS   $4, R4, R4
	BNE    loop

	VST1.P [V0.D2, V1.D2, V2.D2, V3.D2], 64(R0)
	VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R0)
	VST1.P [V8.D2, V9.D2, V10.D2, V11.D2], 64(R0)
	VST1.P [V12.D2, V13.D2, V14.D2, V15.D2], 64(R0)
	RET

// func addFourVector(dst *float64, n int, scales *[4]float64, x0, x1, x2, x3 *float64)
TEXT ·addFourVector(SB), NOSPLIT, $0-56
	MOVD dst+0(FP), R0
	MOVD n+8(FP), R1
	MOVD scales+16(FP), R2
	MOVD x0+24(FP), R3
	MOVD x1+32(FP), R4
	MOVD x2+40(FP), R5
	MOVD x3+48(FP), R6

	// V0 to V3 hold each scale twice.
	VLD1R.P 8(R2), [V0.D2]
	VLD1R.P 8(R2), [V1.D2]
	VLD1R.P 8(R2), [V2.D2]
	VLD1R.P 8(R2), [V3.D2]

loop:
	VLD1   (R0), [V4.D2, V5.D2]
	VLD1.P 32(R3), [V16.D2, V17.D2]
	VLD1.P 32(R4), [V18.D2, V19.D2]
	VLD1.P 32(R5), [V20.D2, V21.D2]
	VLD1.P 32(R6), [V22.D2, V23.D2]
	VFMLA  V0.D2, V16.D2, V4.D2
	VFMLA  V0.D2, V17.D2, V5.D2
	VFMLA  V1.D2, V18.D2, V4.D2
	VFMLA  V1.D2, V19.D2, V5.D2
	VFMLA  V2.D2, V20.D2, V4.D2
	VFMLA  V2.D2, V21.D2, V5.D2
	VFMLA  V3.D2, V22.D2, V4.D2
	VFMLA  V3.D2, V23.D2, V5.D2
	VST1.P [V4.D2, V5.D2], 32(R0)
	SUBS   $4, R1, R1
	BNE    loop
	RET
