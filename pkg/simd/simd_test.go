package simd

import (
	"math"
	"testing"
)

func TestDotProduct(t *testing.T) {
	tests := []struct {
		name string
		a, b []float32
		want float32
	}{
		{"simple", []float32{1, 2, 3}, []float32{4, 5, 6}, 32},
		{"zeros", []float32{0, 0, 0}, []float32{1, 2, 3}, 0},
		{"ones", []float32{1, 1, 1, 1}, []float32{1, 1, 1, 1}, 4},
		{"large", make128(), make128Ones(), 128},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := DotProduct(tt.a, tt.b)
			if math.Abs(float64(got-tt.want)) > 0.01 {
				t.Errorf("DotProduct() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestEuclideanDistance(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{0, 1, 0}
	got := EuclideanDistance(a, b)
	want := float32(math.Sqrt(2))
	if math.Abs(float64(got-want)) > 0.01 {
		t.Errorf("EuclideanDistance() = %v, want %v", got, want)
	}
}

func TestCosineSimilarity(t *testing.T) {
	// Identical vectors should have similarity 1.0
	a := []float32{1, 2, 3}
	got := CosineSimilarity(a, a)
	if math.Abs(float64(got-1.0)) > 0.01 {
		t.Errorf("CosineSimilarity(same) = %v, want 1.0", got)
	}

	// Orthogonal vectors should have similarity 0.0
	x := []float32{1, 0, 0, 0}
	y := []float32{0, 1, 0, 0}
	got = CosineSimilarity(x, y)
	if math.Abs(float64(got)) > 0.01 {
		t.Errorf("CosineSimilarity(ortho) = %v, want 0.0", got)
	}
}

func BenchmarkDotProduct128(b *testing.B) {
	a := make128()
	c := make128Ones()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		DotProduct(a, c)
	}
}

func BenchmarkDotProduct1024(b *testing.B) {
	a := makeN(1024)
	c := makeN(1024)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		DotProduct(a, c)
	}
}

func make128() []float32 {
	v := make([]float32, 128)
	for i := range v {
		v[i] = 1.0
	}
	return v
}

func make128Ones() []float32 {
	v := make([]float32, 128)
	for i := range v {
		v[i] = 1.0
	}
	return v
}

func makeN(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(i) * 0.001
	}
	return v
}
