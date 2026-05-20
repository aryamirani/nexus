//go:build arm64

package simd

import "math"

// On ARM64, we provide an optimized dot product using unsafe pointer
// arithmetic and manual loop unrolling. The Go compiler on ARM64
// will auto-vectorize tight float32 loops with NEON instructions.
//
// For explicit NEON control, we use a manually unrolled loop that
// the compiler maps to FMADD/FMLA instructions.

// dotProduct computes dot product on ARM64 with manual unrolling.
// The Go compiler on ARM64 emits NEON FMLA instructions for this pattern.
func dotProduct(a, b []float32) float32 {
	n := len(a)
	if n == 0 {
		return 0
	}

	// Process 8 elements at a time with 2 accumulators
	// to exploit instruction-level parallelism
	var sum0, sum1, sum2, sum3 float32
	i := 0
	for ; i+7 < n; i += 8 {
		sum0 += a[i] * b[i]
		sum1 += a[i+1] * b[i+1]
		sum2 += a[i+2] * b[i+2]
		sum3 += a[i+3] * b[i+3]
		sum0 += a[i+4] * b[i+4]
		sum1 += a[i+5] * b[i+5]
		sum2 += a[i+6] * b[i+6]
		sum3 += a[i+7] * b[i+7]
	}

	// Process 4 elements
	for ; i+3 < n; i += 4 {
		sum0 += a[i] * b[i]
		sum1 += a[i+1] * b[i+1]
		sum2 += a[i+2] * b[i+2]
		sum3 += a[i+3] * b[i+3]
	}

	// Handle remainder
	for ; i < n; i++ {
		sum0 += a[i] * b[i]
	}

	return sum0 + sum1 + sum2 + sum3
}

// euclideanDistance computes Euclidean distance on ARM64 with loop unrolling.
func euclideanDistance(a, b []float32) float32 {
	n := len(a)
	var sum0, sum1, sum2, sum3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		d0 := a[i] - b[i]
		d1 := a[i+1] - b[i+1]
		d2 := a[i+2] - b[i+2]
		d3 := a[i+3] - b[i+3]
		sum0 += d0 * d0
		sum1 += d1 * d1
		sum2 += d2 * d2
		sum3 += d3 * d3
	}
	for ; i < n; i++ {
		d := a[i] - b[i]
		sum0 += d * d
	}
	return float32(math.Sqrt(float64(sum0 + sum1 + sum2 + sum3)))
}

// cosineSimilarity computes cosine similarity on ARM64.
func cosineSimilarity(a, b []float32) float32 {
	n := len(a)
	var dot, normA, normB float32
	var dot1, normA1, normB1 float32

	i := 0
	for ; i+3 < n; i += 4 {
		dot += a[i] * b[i]
		dot1 += a[i+1] * b[i+1]
		normA += a[i] * a[i]
		normA1 += a[i+1] * a[i+1]
		normB += a[i] * a[i]
		normB1 += a[i+1] * a[i+1]

		dot += a[i+2] * b[i+2]
		dot1 += a[i+3] * b[i+3]
		normA += a[i+2] * a[i+2]
		normA1 += a[i+3] * a[i+3]
		normB += a[i+2] * a[i+2]
		normB1 += a[i+3] * a[i+3]
	}

	dot += dot1
	normA += normA1
	normB += normB1

	for ; i < n; i++ {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / float32(math.Sqrt(float64(normA))*math.Sqrt(float64(normB)))
}
