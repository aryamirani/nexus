// Package simd provides SIMD-optimized vector distance functions.
//
// On ARM64 (Apple Silicon), the DotProduct function uses ARM NEON
// instructions for hardware-accelerated computation. On AMD64 (x86_64),
// it uses AVX2 instructions. A pure Go fallback is used on all other
// architectures.
package simd

// DotProduct computes the dot product of two float32 slices.
// It dispatches to architecture-specific SIMD implementations when available.
func DotProduct(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("simd: mismatched vector lengths")
	}
	if len(a) == 0 {
		return 0
	}
	return dotProduct(a, b)
}

// EuclideanDistance computes the Euclidean distance between two float32 slices.
func EuclideanDistance(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("simd: mismatched vector lengths")
	}
	return euclideanDistance(a, b)
}

// CosineSimilarity computes the cosine similarity between two float32 slices.
func CosineSimilarity(a, b []float32) float32 {
	if len(a) != len(b) {
		panic("simd: mismatched vector lengths")
	}
	return cosineSimilarity(a, b)
}
