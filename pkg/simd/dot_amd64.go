//go:build amd64

package simd

import "math"

// dotProductAVX2 computes dot product using AVX2 SIMD instructions.
// Processes 8 float32 values per iteration using 256-bit YMM registers.
//
//go:noescape
func dotProductAVX2(a, b *float32, n int) float32

// dotProduct dispatches to AVX2 implementation for float32 dot product.
func dotProduct(a, b []float32) float32 {
	n := len(a)
	if n == 0 {
		return 0
	}
	if n >= 8 {
		return dotProductAVX2(&a[0], &b[0], n)
	}
	var sum float32
	for i := 0; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// euclideanDistance computes Euclidean distance on amd64.
func euclideanDistance(a, b []float32) float32 {
	var sum float32
	for i := range a {
		diff := a[i] - b[i]
		sum += diff * diff
	}
	return float32(math.Sqrt(float64(sum)))
}

// cosineSimilarity computes cosine similarity on amd64.
func cosineSimilarity(a, b []float32) float32 {
	var dot, normA, normB float32
	n := len(a)
	if n >= 8 {
		dot = dotProductAVX2(&a[0], &b[0], n)
		normA = dotProductAVX2(&a[0], &a[0], n)
		normB = dotProductAVX2(&b[0], &b[0], n)
	} else {
		for i := range a {
			dot += a[i] * b[i]
			normA += a[i] * a[i]
			normB += b[i] * b[i]
		}
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / float32(math.Sqrt(float64(normA))*math.Sqrt(float64(normB)))
}
