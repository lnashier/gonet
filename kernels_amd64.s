//go:build !purego

#include "textflag.h"

// The kernels multiply and add in two steps, although most processors with AVX2
// can do both in one. That would round differently from the Go versions.

// ROW adds the products of four values of a row, at address p, and of x, in Y8,
// to the row's partial sums in sum.
#define ROW(p, sum) \
	VMULPD p, Y8, Y9 \
	VADDPD Y9, sum, sum

// func sumRowsVector(parts *[8][4]float64, rows *float64, stride int, x *float64, n int)
TEXT ·sumRowsVector(SB), NOSPLIT, $0-40
	MOVQ parts+0(FP), AX
	MOVQ rows+8(FP), DI
	MOVQ stride+16(FP), DX
	MOVQ x+24(FP), BX
	MOVQ n+32(FP), CX
	SHLQ $3, DX
	LEAQ (DX)(DX*2), R8

	// DI points to rows 0 to 3, and SI to rows 4 to 7.
	LEAQ (DI)(DX*4), SI

	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	VXORPD Y4, Y4, Y4
	VXORPD Y5, Y5, Y5
	VXORPD Y6, Y6, Y6
	VXORPD Y7, Y7, Y7

loop:
	VMOVUPD (BX), Y8
	ROW((DI), Y0)
	ROW((DI)(DX*1), Y1)
	ROW((DI)(DX*2), Y2)
	ROW((DI)(R8*1), Y3)
	ROW((SI), Y4)
	ROW((SI)(DX*1), Y5)
	ROW((SI)(DX*2), Y6)
	ROW((SI)(R8*1), Y7)
	ADDQ    $32, BX
	ADDQ    $32, DI
	ADDQ    $32, SI
	SUBQ    $4, CX
	JNZ     loop

	VMOVUPD Y0, (AX)
	VMOVUPD Y1, 32(AX)
	VMOVUPD Y2, 64(AX)
	VMOVUPD Y3, 96(AX)
	VMOVUPD Y4, 128(AX)
	VMOVUPD Y5, 160(AX)
	VMOVUPD Y6, 192(AX)
	VMOVUPD Y7, 224(AX)
	VZEROUPPER
	RET

// func addFourVector(dst *float64, n int, scales *[4]float64, x0, x1, x2, x3 *float64)
TEXT ·addFourVector(SB), NOSPLIT, $0-56
	MOVQ dst+0(FP), DI
	MOVQ n+8(FP), CX
	MOVQ scales+16(FP), DX
	MOVQ x0+24(FP), R8
	MOVQ x1+32(FP), R9
	MOVQ x2+40(FP), R10
	MOVQ x3+48(FP), R11

	// Y0 to Y3 hold each scale four times.
	VBROADCASTSD (DX), Y0
	VBROADCASTSD 8(DX), Y1
	VBROADCASTSD 16(DX), Y2
	VBROADCASTSD 24(DX), Y3
	XORQ         AX, AX

loop:
	VMOVUPD (DI)(AX*8), Y4
	VMULPD  (R8)(AX*8), Y0, Y5
	VADDPD  Y5, Y4, Y4
	VMULPD  (R9)(AX*8), Y1, Y5
	VADDPD  Y5, Y4, Y4
	VMULPD  (R10)(AX*8), Y2, Y5
	VADDPD  Y5, Y4, Y4
	VMULPD  (R11)(AX*8), Y3, Y5
	VADDPD  Y5, Y4, Y4
	VMOVUPD Y4, (DI)(AX*8)
	ADDQ    $4, AX
	CMPQ    AX, CX
	JLT     loop
	VZEROUPPER
	RET

// func cpuid(leaf, subleaf uint32) (eax, ebx, ecx, edx uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL leaf+0(FP), AX
	MOVL subleaf+4(FP), CX
	CPUID
	MOVL AX, eax+8(FP)
	MOVL BX, ebx+12(FP)
	MOVL CX, ecx+16(FP)
	MOVL DX, edx+20(FP)
	RET

// func xgetbv() (eax uint32)
TEXT ·xgetbv(SB), NOSPLIT, $0-4
	XORL CX, CX
	XGETBV
	MOVL AX, eax+0(FP)
	RET
