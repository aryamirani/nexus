//go:build amd64

#include "textflag.h"

// func dotProductAVX2(a, b *float32, n int) float32
//
// AMD64 AVX2 SIMD implementation of float32 dot product.
// Processes 8 floats per iteration using 256-bit YMM registers.
//
// Arguments:
//   a: pointer to first float32 slice data
//   b: pointer to second float32 slice data
//   n: number of elements
//
// Returns:
//   float32 dot product result
TEXT ·dotProductAVX2(SB), NOSPLIT, $0-28
	MOVQ	a+0(FP), SI        // SI = &a[0]
	MOVQ	b+8(FP), DI        // DI = &b[0]
	MOVQ	n+16(FP), CX       // CX = len

	// Zero the YMM accumulator
	VXORPS	Y0, Y0, Y0         // Y0 = 0 (accumulator)

	// Calculate number of AVX2 iterations (n / 8)
	MOVQ	CX, DX
	SHRQ	$3, DX              // DX = n >> 3
	ANDQ	$7, CX              // CX = n & 7 (remainder)

	TESTQ	DX, DX
	JZ	scalar_start

avx2_loop:
	// Load 8 floats from a[] into Y1
	VMOVUPS	(SI), Y1

	// Load 8 floats from b[] into Y2
	VMOVUPS	(DI), Y2

	// Fused multiply-add: Y0 += Y1 * Y2
	VFMADD231PS	Y1, Y2, Y0

	// Advance pointers by 32 bytes (8 * 4)
	ADDQ	$32, SI
	ADDQ	$32, DI

	DECQ	DX
	JNZ	avx2_loop

	// Horizontal sum: reduce Y0 (8 floats) to a single scalar
	// Extract high 128 bits and add to low 128 bits
	VEXTRACTF128	$1, Y0, X1
	VADDPS	X1, X0, X0

	// Horizontal add within 128-bit register
	VHADDPS	X0, X0, X0
	VHADDPS	X0, X0, X0

	// Handle remainder
	JMP	scalar_check

scalar_start:
	VXORPS	X0, X0, X0

scalar_loop:
	VMOVSS	(SI), X1
	VMOVSS	(DI), X2
	VFMADD231SS	X1, X2, X0

	ADDQ	$4, SI
	ADDQ	$4, DI
	DECQ	CX

scalar_check:
	TESTQ	CX, CX
	JNZ	scalar_loop

	// Clean up AVX state
	VZEROUPPER

	// Store result and return
	MOVSS	X0, ret+24(FP)
	RET
