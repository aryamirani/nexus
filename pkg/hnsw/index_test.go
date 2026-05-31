package hnsw

import (
	"bytes"
	"fmt"
	"math/rand"
	"testing"
)

func TestInsertAndSearch(t *testing.T) {
	cfg := DefaultConfig(3)
	idx := NewIndex(cfg)

	// Insert some vectors
	vectors := map[string][]float32{
		"a": {1, 0, 0},
		"b": {0, 1, 0},
		"c": {0, 0, 1},
		"d": {1, 1, 0},
		"e": {1, 1, 1},
	}

	for id, vec := range vectors {
		if err := idx.Insert(id, vec, nil); err != nil {
			t.Fatalf("Insert(%s) failed: %v", id, err)
		}
	}

	if idx.Len() != 5 {
		t.Fatalf("expected 5 vectors, got %d", idx.Len())
	}

	// Search for nearest to [1, 0, 0]
	results, err := idx.Search([]float32{1, 0, 0}, 3)
	if err != nil {
		t.Fatalf("Search failed: %v", err)
	}

	if len(results) == 0 {
		t.Fatal("expected at least one result")
	}

	// The closest vector to [1,0,0] should be "a"
	if results[0].ID != "a" {
		t.Errorf("expected closest to be 'a', got %q", results[0].ID)
	}
}

func TestDuplicateInsert(t *testing.T) {
	idx := NewIndex(DefaultConfig(2))
	if err := idx.Insert("x", []float32{1, 2}, nil); err != nil {
		t.Fatal(err)
	}
	if err := idx.Insert("x", []float32{3, 4}, nil); err == nil {
		t.Fatal("expected error on duplicate insert")
	}
}

func TestDimensionMismatch(t *testing.T) {
	idx := NewIndex(DefaultConfig(3))
	if err := idx.Insert("x", []float32{1, 2}, nil); err == nil {
		t.Fatal("expected error on dimension mismatch")
	}
}

func TestDelete(t *testing.T) {
	idx := NewIndex(DefaultConfig(2))
	idx.Insert("x", []float32{1, 2}, nil)
	if !idx.Delete("x") {
		t.Fatal("expected delete to return true")
	}
	if idx.Delete("x") {
		t.Fatal("expected delete of missing to return false")
	}
}

func TestSerializeDeserialize(t *testing.T) {
	cfg := DefaultConfig(4)
	idx := NewIndex(cfg)

	for i := 0; i < 100; i++ {
		vec := make([]float32, 4)
		for j := range vec {
			vec[j] = rand.Float32()
		}
		if err := idx.Insert(
			fmt.Sprintf("vec-%d", i),
			vec,
			map[string]string{"index": fmt.Sprintf("%d", i)},
		); err != nil {
			t.Fatalf("Insert failed: %v", err)
		}
	}

	// Serialize
	var buf bytes.Buffer
	if err := idx.Serialize(&buf); err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}

	// Deserialize into a new index
	idx2 := NewIndex(cfg)
	if err := idx2.Deserialize(&buf); err != nil {
		t.Fatalf("Deserialize failed: %v", err)
	}

	if idx2.Len() != idx.Len() {
		t.Fatalf("deserialized index has %d nodes, expected %d", idx2.Len(), idx.Len())
	}

	// Search should return the same results
	query := []float32{0.5, 0.5, 0.5, 0.5}
	r1, _ := idx.Search(query, 5)
	r2, _ := idx2.Search(query, 5)

	if len(r1) != len(r2) {
		t.Fatalf("result count mismatch: %d vs %d", len(r1), len(r2))
	}

	for i := range r1 {
		if r1[i].ID != r2[i].ID {
			t.Errorf("result %d mismatch: %s vs %s", i, r1[i].ID, r2[i].ID)
		}
	}
}

func BenchmarkInsert(b *testing.B) {
	cfg := DefaultConfig(128)
	idx := NewIndex(cfg)

	vectors := make([][]float32, b.N)
	for i := range vectors {
		vec := make([]float32, 128)
		for j := range vec {
			vec[j] = rand.Float32()
		}
		vectors[i] = vec
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		idx.Insert(fmt.Sprintf("v-%d", i), vectors[i], nil)
	}
}

func BenchmarkSearch(b *testing.B) {
	cfg := DefaultConfig(128)
	idx := NewIndex(cfg)

	// Pre-populate with 10k vectors
	for i := 0; i < 10000; i++ {
		vec := make([]float32, 128)
		for j := range vec {
			vec[j] = rand.Float32()
		}
		idx.Insert(fmt.Sprintf("v-%d", i), vec, nil)
	}

	query := make([]float32, 128)
	for j := range query {
		query[j] = rand.Float32()
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		idx.Search(query, 10)
	}
}
