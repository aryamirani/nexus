// Package coordinator implements consistent hash sharding and
// scatter-gather search across multiple Raft groups (shards).
// It is the routing layer that enables billion-scale vector storage
// by distributing data across multiple independent Raft groups.
package coordinator

import (
	"fmt"
	"sync"

	"github.com/aryamirani/nexus/pkg/hnsw"
	"github.com/serialx/hashring"
)

// ShardInfo holds information about a single shard (Raft group).
type ShardInfo struct {
	ID       string
	GRPCAddr string
}

// Coordinator routes vector operations to the correct shard using
// consistent hashing. For search queries, it implements scatter-gather
// to query all shards and merge the top-K results.
type Coordinator struct {
	mu       sync.RWMutex
	ring     *hashring.HashRing
	shards   map[string]*ShardInfo
	shardIDs []string
}

// NewCoordinator creates a new coordinator with the given shards.
func NewCoordinator(shards []ShardInfo) *Coordinator {
	shardIDs := make([]string, len(shards))
	shardMap := make(map[string]*ShardInfo, len(shards))

	for i, s := range shards {
		shardIDs[i] = s.ID
		info := s
		shardMap[s.ID] = &info
	}

	return &Coordinator{
		ring:     hashring.New(shardIDs),
		shards:   shardMap,
		shardIDs: shardIDs,
	}
}

// GetShard returns the shard responsible for the given vector ID.
func (c *Coordinator) GetShard(vectorID string) (*ShardInfo, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	shardID, ok := c.ring.GetNode(vectorID)
	if !ok {
		return nil, fmt.Errorf("coordinator: no shard available for key %q", vectorID)
	}

	shard, exists := c.shards[shardID]
	if !exists {
		return nil, fmt.Errorf("coordinator: shard %q not found", shardID)
	}

	return shard, nil
}

// GetAllShards returns all registered shards for scatter-gather queries.
func (c *Coordinator) GetAllShards() []*ShardInfo {
	c.mu.RLock()
	defer c.mu.RUnlock()

	shards := make([]*ShardInfo, 0, len(c.shards))
	for _, s := range c.shards {
		shards = append(shards, s)
	}
	return shards
}

// AddShard dynamically adds a new shard to the coordinator.
func (c *Coordinator) AddShard(shard ShardInfo) {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.shardIDs = append(c.shardIDs, shard.ID)
	info := shard
	c.shards[shard.ID] = &info
	c.ring = hashring.New(c.shardIDs)
}

// RemoveShard removes a shard from the coordinator.
func (c *Coordinator) RemoveShard(shardID string) {
	c.mu.Lock()
	defer c.mu.Unlock()

	delete(c.shards, shardID)
	newIDs := make([]string, 0, len(c.shardIDs))
	for _, id := range c.shardIDs {
		if id != shardID {
			newIDs = append(newIDs, id)
		}
	}
	c.shardIDs = newIDs
	c.ring = hashring.New(c.shardIDs)
}

// NumShards returns the number of shards.
func (c *Coordinator) NumShards() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.shards)
}

// MergeResults merges search results from multiple shards and returns
// the top-K results sorted by distance. This is the "gather" phase
// of the scatter-gather search pattern.
func MergeResults(shardResults [][]hnsw.SearchResult, k int) []hnsw.SearchResult {
	// Flatten all results
	var all []hnsw.SearchResult
	for _, results := range shardResults {
		all = append(all, results...)
	}

	// Sort by distance (ascending)
	for i := 0; i < len(all); i++ {
		for j := i + 1; j < len(all); j++ {
			if all[j].Distance < all[i].Distance {
				all[i], all[j] = all[j], all[i]
			}
		}
	}

	// Return top-K
	if len(all) > k {
		return all[:k]
	}
	return all
}
