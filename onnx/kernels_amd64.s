//go:build !purego

#include "textflag.h"

// ROW adds the products of one value of a and 16 values of b, in Y0 and Y1, to
// the sums of a row.
#define ROW(value, first, second) \
	VBROADCASTSS value, Y2 \
	VFMADD231PS  Y0, Y2, first \
	VFMADD231PS  Y1, Y2, second

// ADDROW adds the sums of a row to dst, and moves on to the next row.
#define ADDROW(first, second) \
	VADDPS  (DI), first, first \
	VADDPS  32(DI), second, second \
	VMOVUPS first, (DI) \
	VMOVUPS second, 32(DI) \
	ADDQ    DX, DI

// func multiplyTileVector(dst *float32, stride int, a, b *float32, depth int)
TEXT ·multiplyTileVector(SB), NOSPLIT, $0-40
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·multiplyTileWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ stride+8(FP), DX
	MOVQ a+16(FP), SI
	MOVQ b+24(FP), BX
	MOVQ depth+32(FP), CX
	SHLQ $2, DX

	// Y4 to Y15 are the sums, two for each of 6 rows.
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11
	VXORPS Y12, Y12, Y12
	VXORPS Y13, Y13, Y13
	VXORPS Y14, Y14, Y14
	VXORPS Y15, Y15, Y15

loop:
	VMOVUPS (BX), Y0
	VMOVUPS 32(BX), Y1
	ROW((SI), Y4, Y5)
	ROW(4(SI), Y6, Y7)
	ROW(8(SI), Y8, Y9)
	ROW(12(SI), Y10, Y11)
	ROW(16(SI), Y12, Y13)
	ROW(20(SI), Y14, Y15)
	ADDQ $64, BX
	ADDQ $24, SI
	DECQ CX
	JNZ  loop

	ADDROW(Y4, Y5)
	ADDROW(Y6, Y7)
	ADDROW(Y8, Y9)
	ADDROW(Y10, Y11)
	ADDROW(Y12, Y13)
	ADDROW(Y14, Y15)
	VZEROUPPER
	RET
