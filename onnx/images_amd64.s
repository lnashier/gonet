//go:build !purego

#include "textflag.h"

// func sumProductsVector(dst, x *float32, n int, offsets *int, weights *float32, count int)
TEXT ·sumProductsVector(SB), NOSPLIT, $0-48
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·sumProductsWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ n+16(FP), CX
	MOVQ offsets+24(FP), BX
	MOVQ weights+32(FP), DX
	MOVQ count+40(FP), R8

loop:
	VMOVUPS (DI), Y0
	VMOVUPS 32(DI), Y1
	XORQ    AX, AX

point:
	MOVQ         (BX)(AX*8), R9
	LEAQ         (SI)(R9*4), R9
	VBROADCASTSS (DX)(AX*4), Y2
	VFMADD231PS  (R9), Y2, Y0
	VFMADD231PS  32(R9), Y2, Y1
	INCQ         AX
	CMPQ         AX, R8
	JLT          point

	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	ADDQ    $64, DI
	ADDQ    $64, SI
	SUBQ    $16, CX
	JNZ     loop
	VZEROUPPER
	RET

// func limitVector(dst, x *float32, n int, low, high float32)
TEXT ·limitVector(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ n+16(FP), CX
	VBROADCASTSS low+24(FP), Y2
	VBROADCASTSS high+28(FP), Y3

loop:
	// The order keeps values that are not a number.
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VMAXPS  Y0, Y2, Y0
	VMAXPS  Y1, Y2, Y1
	VMINPS  Y0, Y3, Y0
	VMINPS  Y1, Y3, Y1
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	ADDQ    $64, SI
	ADDQ    $64, DI
	SUBQ    $16, CX
	JNZ     loop
	VZEROUPPER
	RET
