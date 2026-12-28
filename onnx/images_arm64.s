//go:build !purego

#include "textflag.h"

// As in kernels_arm64.s, WORD gives the code of instructions that the Go
// assembler does not know, and the comments name them.

// func sumProductsVector(dst, x *float32, n int, offsets *int, weights *float32, count int)
TEXT ·sumProductsVector(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD n+16(FP), R2
	MOVD offsets+24(FP), R3
	MOVD weights+32(FP), R4
	MOVD count+40(FP), R5

loop:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	MOVD R3, R6
	MOVD R4, R7
	MOVD R5, R8

point:
	MOVD.P  8(R6), R9
	ADD     R9<<2, R1, R9
	VLD1    (R9), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1R.P 4(R7), [V16.S4]
	WORD $0x4E30CC80 // FMLA V0.4S, V4.4S, V16.4S
	WORD $0x4E30CCA1 // FMLA V1.4S, V5.4S, V16.4S
	WORD $0x4E30CCC2 // FMLA V2.4S, V6.4S, V16.4S
	WORD $0x4E30CCE3 // FMLA V3.4S, V7.4S, V16.4S
	SUBS    $1, R8
	BNE     point

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	ADD    $64, R1
	SUBS   $16, R2
	BNE    loop
	RET

// func limitVector(dst, x *float32, n int, low, high float32)
TEXT ·limitVector(SB), NOSPLIT, $0-32
	MOVD  dst+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  n+16(FP), R2
	FMOVS low+24(FP), F16
	FMOVS high+28(FP), F17
	VDUP  V16.S[0], V16.S4
	VDUP  V17.S[0], V17.S4

loop:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4E30F400 // FMAX V0.4S, V0.4S, V16.4S
	WORD $0x4E30F421 // FMAX V1.4S, V1.4S, V16.4S
	WORD $0x4E30F442 // FMAX V2.4S, V2.4S, V16.4S
	WORD $0x4E30F463 // FMAX V3.4S, V3.4S, V16.4S
	WORD $0x4EB1F400 // FMIN V0.4S, V0.4S, V17.4S
	WORD $0x4EB1F421 // FMIN V1.4S, V1.4S, V17.4S
	WORD $0x4EB1F442 // FMIN V2.4S, V2.4S, V17.4S
	WORD $0x4EB1F463 // FMIN V3.4S, V3.4S, V17.4S
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUBS   $16, R2
	BNE    loop
	RET
