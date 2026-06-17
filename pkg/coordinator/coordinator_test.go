package coordinator

import (
	"fmt"
	"testing"

	"github.com/aryamirani/nexus/pkg/hnsw"
)

func TestGetShard(t *testing.T) {
	shards := []ShardInfo{
		{ID: "shard-0", GRPCAddr: "localhost:50051"},
		{ID: "shard-1", GRPCAddr: "localhost:50052"},
		{ID: "shard-2", GRPCAddr: "localhost:50053"},
	}
	coord := NewCoordinator(shards)

	// Same key should always route to the same shard
	shard1, err := coord.GetShard("vector-123")
	if err != nil {
		t.Fatal(err)
	}
	shard2, err := coord.GetShard("vector-123")
	if err != nil {
		t.Fatal(err)
	}
	if shard1.ID != shard2.ID {
		t.Errorf("inconsistent routing: %s vs %s", shard1.ID, shard2.ID)
	}

	// Different keys should distribute across shards
	seen := make(map[string]bool)
	for i := 0; i < 100; i++ {
		s, _ := coord.GetShard(fmt.Sprintf("key-%d", i))
		seen[s.ID] = true
	}
	if len(seen) < 2 {
		t.Error("expected distribution across multiple shards")
	}
}

func TestAddRemoveShard(t *testing.T) {
	coord := NewCoordinator([]ShardInfo{
		{ID: "shard-0", GRPCAddr: "localhost:50051"},
	})

	if coord.NumShards() != 1 {
		t.Fatalf("expected 1 shard, got %d", coord.NumShards())
	}

	coord.AddShard(ShardInfo{ID: "shard-1", GRPCAddr: "localhost:50052"})
	if coord.NumShards() != 2 {
		t.Fatalf("expected 2 shards, got %d", coord.NumShards())
	}

	coord.RemoveShard("shard-0")
	if coord.NumShards() != 1 {
		t.Fatalf("expected 1 shard, got %d", coord.NumShards())
	}
}

func TestMergeResults(t *testing.T) {
	shardResults := [][]hnsw.SearchResult{
		{
			{ID: "a", Distance: 0.5},
			{ID: "b", Distance: 1.2},
		},
		{
			{ID: "c", Distance: 0.1},
			{ID: "d", Distance: 0.8},
		},
	}

	merged := MergeResults(shardResults, 3)
	if len(merged) != 3 {
		t.Fatalf("expected 3 results, got %d", len(merged))
	}
	if merged[0].ID != "c" {
		t.Errorf("expected closest to be 'c', got %q", merged[0].ID)
	}
	if merged[1].ID != "a" {
		t.Errorf("expected second to be 'a', got %q", merged[1].ID)
	}
}
