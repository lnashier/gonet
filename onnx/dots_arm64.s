//go:build !purego

#include "textflag.h"

// The Go assembler has no names for the instructions given as WORD. The comments
// say what they do. SDOT multiplies four pairs of bytes and adds the products to
// a sum of 32 bits.

// START sets the sums of a row, in three registers, to the numbers of the columns
// plus that of the row.
#define START(row, first, second, third) \
	VDUP row, V5.S4 \
	VADD V5.S4, V0.S4, first \
	VADD V5.S4, V1.S4, second \
	VADD V5.S4, V2.S4, third

// STORE converts the sums of a row, in three registers given by number, to
// floating-point numbers, multiplies them by the scales in V0 to V2, and writes
// them to dst. The codes are SCVTF V5.4S, first.4S and FMUL V5.4S, V5.4S, V0.4S
// and so on.
#define STORE(first, second, third) \
	WORD $(0x4E21D805 | first<<5) \
	WORD $(0x4E21D806 | second<<5) \
	WORD $(0x4E21D807 | third<<5) \
	WORD $0x6E20DCA5 \
	WORD $0x6E21DCC6 \
	WORD $0x6E22DCE7 \
	VST1 [V5.S4, V6.S4, V7.S4], (R0) \
	ADD  R1, R0

// func dotTileVector(dst *float32, stride int, a, b *uint8, groups int, t *dotAdjustment)
TEXT ·dotTileVector(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD stride+8(FP), R1
	MOVD a+16(FP), R2
	MOVD b+24(FP), R3
	MOVD groups+32(FP), R4
	MOVD t+40(FP), R5
	LSL  $2, R1

	// V8 to V31 are the sums, three for each of 8 rows.
	VLD1.P 32(R5), [V3.S4, V4.S4]
	VLD1.P 48(R5), [V0.S4, V1.S4, V2.S4]
	START(V3.S[0], V8.S4, V9.S4, V10.S4)
	START(V3.S[1], V11.S4, V12.S4, V13.S4)
	START(V3.S[2], V14.S4, V15.S4, V16.S4)
	START(V3.S[3], V17.S4, V18.S4, V19.S4)
	START(V4.S[0], V20.S4, V21.S4, V22.S4)
	START(V4.S[1], V23.S4, V24.S4, V25.S4)
	START(V4.S[2], V26.S4, V27.S4, V28.S4)
	START(V4.S[3], V29.S4, V30.S4, V31.S4)

loop:
	// V0 to V2 are a group for 12 columns of b, and V3 and V4 one for 8 rows of a.
	VLD1.P 48(R3), [V0.B16, V1.B16, V2.B16]
	VLD1.P 32(R2), [V3.B16, V4.B16]
	WORD $0x4F83E008 // SDOT V8.4S, V0.16B, V3.4B[0]
	WORD $0x4F83E029 // SDOT V9.4S, V1.16B, V3.4B[0]
	WORD $0x4F83E04A // SDOT V10.4S, V2.16B, V3.4B[0]
	WORD $0x4FA3E00B // SDOT V11.4S, V0.16B, V3.4B[1]
	WORD $0x4FA3E02C // SDOT V12.4S, V1.16B, V3.4B[1]
	WORD $0x4FA3E04D // SDOT V13.4S, V2.16B, V3.4B[1]
	WORD $0x4F83E80E // SDOT V14.4S, V0.16B, V3.4B[2]
	WORD $0x4F83E82F // SDOT V15.4S, V1.16B, V3.4B[2]
	WORD $0x4F83E850 // SDOT V16.4S, V2.16B, V3.4B[2]
	WORD $0x4FA3E811 // SDOT V17.4S, V0.16B, V3.4B[3]
	WORD $0x4FA3E832 // SDOT V18.4S, V1.16B, V3.4B[3]
	WORD $0x4FA3E853 // SDOT V19.4S, V2.16B, V3.4B[3]
	WORD $0x4F84E014 // SDOT V20.4S, V0.16B, V4.4B[0]
	WORD $0x4F84E035 // SDOT V21.4S, V1.16B, V4.4B[0]
	WORD $0x4F84E056 // SDOT V22.4S, V2.16B, V4.4B[0]
	WORD $0x4FA4E017 // SDOT V23.4S, V0.16B, V4.4B[1]
	WORD $0x4FA4E038 // SDOT V24.4S, V1.16B, V4.4B[1]
	WORD $0x4FA4E059 // SDOT V25.4S, V2.16B, V4.4B[1]
	WORD $0x4F84E81A // SDOT V26.4S, V0.16B, V4.4B[2]
	WORD $0x4F84E83B // SDOT V27.4S, V1.16B, V4.4B[2]
	WORD $0x4F84E85C // SDOT V28.4S, V2.16B, V4.4B[2]
	WORD $0x4FA4E81D // SDOT V29.4S, V0.16B, V4.4B[3]
	WORD $0x4FA4E83E // SDOT V30.4S, V1.16B, V4.4B[3]
	WORD $0x4FA4E85F // SDOT V31.4S, V2.16B, V4.4B[3]
	SUBS $1, R4
	BNE  loop

	VLD1 (R5), [V0.S4, V1.S4, V2.S4]
	STORE(8, 9, 10)
	STORE(11, 12, 13)
	STORE(14, 15, 16)
	STORE(17, 18, 19)
	STORE(20, 21, 22)
	STORE(23, 24, 25)
	STORE(26, 27, 28)
	STORE(29, 30, 31)
	RET

// func sumFourVector(sums *int32, src *uint8, stride, groups int)
TEXT ·sumFourVector(SB), NOSPLIT, $0-32
	MOVD  sums+0(FP), R0
	MOVD  src+8(FP), R1
	MOVD  stride+16(FP), R2
	MOVD  groups+24(FP), R3
	VMOVI $1, V1.B16
	VEOR  V2.B16, V2.B16, V2.B16

loop:
	VLD1 (R1), [V0.B16]
	ADD  R2, R1
	WORD $0x4E819402 // SDOT V2.4S, V0.16B, V1.16B
	SUBS $1, R3
	BNE  loop
	VST1 [V2.S4], (R0)
	RET

// func interleaveVector(dst, src *uint8, groups int, flip uint8)
TEXT ·interleaveVector(SB), NOSPLIT, $0-25
	MOVD  dst+0(FP), R0
	MOVD  src+8(FP), R1
	MOVD  groups+16(FP), R2
	MOVBU flip+24(FP), R3
	VDUP  R3, V16.B16
	MOVD  $12, R4

loop:
	// V0 to V3 are four rows. First every other row goes together, then all.
	VLD1.P (R1)(R4), [V0.B16]
	VLD1.P (R1)(R4), [V1.B16]
	VLD1.P (R1)(R4), [V2.B16]
	VLD1.P (R1)(R4), [V3.B16]
	VZIP1  V2.B16, V0.B16, V4.B16
	VZIP2  V2.B16, V0.B16, V5.B16
	VZIP1  V3.B16, V1.B16, V6.B16
	VZIP2  V3.B16, V1.B16, V7.B16
	VZIP1  V6.B16, V4.B16, V0.B16
	VZIP2  V6.B16, V4.B16, V1.B16
	VZIP1  V7.B16, V5.B16, V2.B16
	VEOR   V16.B16, V0.B16, V0.B16
	VEOR   V16.B16, V1.B16, V1.B16
	VEOR   V16.B16, V2.B16, V2.B16
	VST1.P [V0.B16, V1.B16, V2.B16], 48(R0)
	SUBS   $1, R2
	BNE    loop
	RET

// func quantizeVector(dst *uint8, src *float32, n int, scale float32, zero int32, flip uint8)
TEXT ·quantizeVector(SB), NOSPLIT, $0-33
	MOVD  dst+0(FP), R0
	MOVD  src+8(FP), R1
	MOVD  n+16(FP), R2
	MOVWU scale+24(FP), R3
	MOVW  zero+28(FP), R4
	MOVBU flip+32(FP), R5
	VDUP  R3, V16.S4
	VDUP  R4, V17.H8
	VDUP  R5, V18.B16

loop:
	// Divide, round to the closest integer, and narrow in two steps. Values
	// outside the range become the closest one in it.
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x6E30FC00 // FDIV V0.4S, V0.4S, V16.4S
	WORD $0x6E30FC21 // FDIV V1.4S, V1.4S, V16.4S
	WORD $0x6E30FC42 // FDIV V2.4S, V2.4S, V16.4S
	WORD $0x6E30FC63 // FDIV V3.4S, V3.4S, V16.4S
	WORD $0x4E21A800 // FCVTNS V0.4S, V0.4S
	WORD $0x4E21A821 // FCVTNS V1.4S, V1.4S
	WORD $0x4E21A842 // FCVTNS V2.4S, V2.4S
	WORD $0x4E21A863 // FCVTNS V3.4S, V3.4S
	WORD $0x0E614804 // SQXTN V4.4H, V0.4S
	WORD $0x4E614824 // SQXTN2 V4.8H, V1.4S
	WORD $0x0E614845 // SQXTN V5.4H, V2.4S
	WORD $0x4E614865 // SQXTN2 V5.8H, V3.4S
	WORD $0x4E710C84 // SQADD V4.8H, V4.8H, V17.8H
	WORD $0x4E710CA5 // SQADD V5.8H, V5.8H, V17.8H
	WORD $0x2E212886 // SQXTUN V6.8B, V4.8H
	WORD $0x6E2128A6 // SQXTUN2 V6.16B, V5.8H
	VEOR   V18.B16, V6.B16, V6.B16
	VST1.P [V6.B16], 16(R0)
	SUBS   $16, R2
	BNE    loop
	RET

// func rangeVector(src *float32, n int) (low, high float32)
TEXT ·rangeVector(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD n+8(FP), R1
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R0), [V4.S4, V5.S4, V6.S4, V7.S4]

loop:
	// V0 to V3 are the smallest values, and V4 to V7 the largest.
	VLD1.P 64(R0), [V16.S4, V17.S4, V18.S4, V19.S4]
	WORD $0x4EB0F400 // FMIN V0.4S, V0.4S, V16.4S
	WORD $0x4EB1F421 // FMIN V1.4S, V1.4S, V17.4S
	WORD $0x4EB2F442 // FMIN V2.4S, V2.4S, V18.4S
	WORD $0x4EB3F463 // FMIN V3.4S, V3.4S, V19.4S
	WORD $0x4E30F484 // FMAX V4.4S, V4.4S, V16.4S
	WORD $0x4E31F4A5 // FMAX V5.4S, V5.4S, V17.4S
	WORD $0x4E32F4C6 // FMAX V6.4S, V6.4S, V18.4S
	WORD $0x4E33F4E7 // FMAX V7.4S, V7.4S, V19.4S
	SUBS $16, R1
	BNE  loop

	WORD $0x4EA1F400 // FMIN V0.4S, V0.4S, V1.4S
	WORD $0x4EA3F442 // FMIN V2.4S, V2.4S, V3.4S
	WORD $0x4EA2F400 // FMIN V0.4S, V0.4S, V2.4S
	WORD $0x4E25F484 // FMAX V4.4S, V4.4S, V5.4S
	WORD $0x4E27F4C6 // FMAX V6.4S, V6.4S, V7.4S
	WORD $0x4E26F484 // FMAX V4.4S, V4.4S, V6.4S
	WORD $0x6EB0F800 // FMINV S0, V0.4S
	WORD $0x6E30F884 // FMAXV S4, V4.4S
	FMOVS F0, low+16(FP)
	FMOVS F4, high+20(FP)
	RET
