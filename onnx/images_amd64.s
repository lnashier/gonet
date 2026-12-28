//go:build !purego

#include "textflag.h"

// func sumProductsVector(dst, x *float32, n int, offsets *int, weights *float32, count int, start float32)
TEXT ·sumProductsVector(SB), NOSPLIT, $0-52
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
	VBROADCASTSS start+48(FP), Y15

loop:
	// Four groups of sums, which the processor can add independently: Y0 and Y1,
	// Y2 and Y3, and so on.
	VMOVAPS Y15, Y0
	VMOVAPS Y15, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	XORQ AX, AX
	CMPQ R8, $4
	JLT  rest

four:
	MOVQ (BX)(AX*8), R9
	VBROADCASTSS (DX)(AX*4), Y8
	VFMADD231PS (SI)(R9*4), Y8, Y0
	VFMADD231PS 32(SI)(R9*4), Y8, Y1
	MOVQ 8(BX)(AX*8), R9
	VBROADCASTSS 4(DX)(AX*4), Y8
	VFMADD231PS (SI)(R9*4), Y8, Y2
	VFMADD231PS 32(SI)(R9*4), Y8, Y3
	MOVQ 16(BX)(AX*8), R9
	VBROADCASTSS 8(DX)(AX*4), Y8
	VFMADD231PS (SI)(R9*4), Y8, Y4
	VFMADD231PS 32(SI)(R9*4), Y8, Y5
	MOVQ 24(BX)(AX*8), R9
	VBROADCASTSS 12(DX)(AX*4), Y8
	VFMADD231PS (SI)(R9*4), Y8, Y6
	VFMADD231PS 32(SI)(R9*4), Y8, Y7
	ADDQ $4, AX
	LEAQ 4(AX), R9
	CMPQ R9, R8
	JLE  four

	// Add up the groups.
	VADDPS Y2, Y0, Y0
	VADDPS Y3, Y1, Y1
	VADDPS Y6, Y4, Y4
	VADDPS Y7, Y5, Y5
	VADDPS Y4, Y0, Y0
	VADDPS Y5, Y1, Y1

rest:
	CMPQ AX, R8
	JGE  done
	MOVQ (BX)(AX*8), R9
	VBROADCASTSS (DX)(AX*4), Y8
	VFMADD231PS (SI)(R9*4), Y8, Y0
	VFMADD231PS 32(SI)(R9*4), Y8, Y1
	INCQ AX
	JMP  rest

done:
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	ADDQ $64, DI
	ADDQ $64, SI
	SUBQ $16, CX
	JNZ  loop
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

// func splitVector(a, b, src *float32, n int)
TEXT ·splitVector(SB), NOSPLIT, $0-32
	MOVQ a+0(FP), DI
	MOVQ b+8(FP), DX
	MOVQ src+16(FP), SI
	MOVQ n+24(FP), CX

loop:
	// Within each half of a register first, then the halves of both.
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VSHUFPS $0x88, Y1, Y0, Y2
	VSHUFPS $0xDD, Y1, Y0, Y3
	VPERMPD $0xD8, Y2, Y2
	VPERMPD $0xD8, Y3, Y3
	VMOVUPS Y2, (DI)
	VMOVUPS Y3, (DX)
	ADDQ    $64, SI
	ADDQ    $32, DI
	ADDQ    $32, DX
	SUBQ    $8, CX
	JNZ     loop
	VZEROUPPER
	RET

// func sumRowsVector(dst, x *float32, n, width, step int, offsets *int, weights *float32, count int, start float32)
TEXT ·sumRowsVector(SB), NOSPLIT, $0-68
	CMPB ·useWide(SB), $0
	JEQ  narrow
	JMP  ·sumRowsWide(SB)

narrow:
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ n+16(FP), CX
	MOVQ width+24(FP), R10
	MOVQ step+32(FP), R11
	MOVQ offsets+40(FP), BX
	MOVQ weights+48(FP), DX
	MOVQ count+56(FP), R8
	SHLQ $2, R10
	SHLQ $2, R11
	LEAQ (R11)(R11*2), R12

	// From the last 16 columns to the first, so that values after the end of a
	// row are replaced by those of the next one.
	LEAQ -64(DI)(CX*4), DI
	LEAQ -64(SI)(CX*4), SI
	VBROADCASTSS start+64(FP), Y15

loop:
	// Y0 to Y7 are the sums, two for each row.
	VMOVAPS Y15, Y0
	VMOVAPS Y15, Y1
	VMOVAPS Y15, Y2
	VMOVAPS Y15, Y3
	VMOVAPS Y15, Y4
	VMOVAPS Y15, Y5
	VMOVAPS Y15, Y6
	VMOVAPS Y15, Y7
	XORQ AX, AX

point:
	MOVQ (BX)(AX*8), R9
	LEAQ (SI)(R9*4), R9
	VBROADCASTSS (DX)(AX*4), Y8
	VFMADD231PS (R9), Y8, Y0
	VFMADD231PS 32(R9), Y8, Y1
	VFMADD231PS (R9)(R11*1), Y8, Y2
	VFMADD231PS 32(R9)(R11*1), Y8, Y3
	VFMADD231PS (R9)(R11*2), Y8, Y4
	VFMADD231PS 32(R9)(R11*2), Y8, Y5
	VFMADD231PS (R9)(R12*1), Y8, Y6
	VFMADD231PS 32(R9)(R12*1), Y8, Y7
	INCQ AX
	CMPQ AX, R8
	JLT  point

	MOVQ DI, R9
	VMOVUPS Y0, (R9)
	VMOVUPS Y1, 32(R9)
	ADDQ R10, R9
	VMOVUPS Y2, (R9)
	VMOVUPS Y3, 32(R9)
	ADDQ R10, R9
	VMOVUPS Y4, (R9)
	VMOVUPS Y5, 32(R9)
	ADDQ R10, R9
	VMOVUPS Y6, (R9)
	VMOVUPS Y7, 32(R9)
	SUBQ $64, DI
	SUBQ $64, SI
	SUBQ $16, CX
	JNZ  loop
	VZEROUPPER
	RET
