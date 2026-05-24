// Package hnsw implements a Hierarchical Navigable Small World graph
// for approximate nearest neighbor search. It provides sub-10ms P99
// latency for KNN queries through a multi-layered navigable graph
// structure with SIMD-accelerated distance computations.
package hnsw

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand"
	"sort"
	"sync"

	"github.com/aryamirani/nexus/pkg/simd"
)

// DistanceFunc defines a function signature for computing distance
// between two vectors.
type DistanceFunc func(a, b []float32) float32

// Node represents a single point in the HNSW graph.
type Node struct {
	ID       string
	Vector   []float32
	Metadata map[string]string
	// Connections per layer. connections[layer] = list of neighbor node indices.
	connections [][]int
	level       int
}

// Index is a Hierarchical Navigable Small World graph for approximate KNN search.
type Index struct {
	mu sync.RWMutex

	nodes      []*Node
	idToIndex  map[string]int
	dim        int
	maxLevel   int
	entryPoint int

	// Hyperparameters
	M              int     // Max number of connections per node per layer
	Mmax           int     // Max connections for layers > 0
	Mmax0          int     // Max connections for layer 0
	efConstruction int     // Size of dynamic candidate list during construction
	efSearch       int     // Size of dynamic candidate list during search
	ml             float64 // Normalization factor for level generation

	distFunc DistanceFunc
}

// Config holds configuration for an HNSW index.
type Config struct {
	Dim            int
	M              int
	EfConstruction int
	EfSearch       int
	DistanceType   string // "euclidean", "cosine", "dot"
}

// DefaultConfig returns a default HNSW configuration suitable for most workloads.
func DefaultConfig(dim int) Config {
	return Config{
		Dim:            dim,
		M:              16,
		EfConstruction: 200,
		EfSearch:       50,
		DistanceType:   "euclidean",
	}
}

// NewIndex creates a new HNSW index with the given configuration.
func NewIndex(cfg Config) *Index {
	var distFunc DistanceFunc
	switch cfg.DistanceType {
	case "cosine":
		distFunc = func(a, b []float32) float32 {
			// Convert cosine similarity to distance
			return 1.0 - simd.CosineSimilarity(a, b)
		}
	case "dot":
		distFunc = func(a, b []float32) float32 {
			return -simd.DotProduct(a, b)
		}
	default:
		distFunc = simd.EuclideanDistance
	}

	return &Index{
		nodes:          make([]*Node, 0),
		idToIndex:      make(map[string]int),
		dim:            cfg.Dim,
		maxLevel:       0,
		entryPoint:     -1,
		M:              cfg.M,
		Mmax:           cfg.M,
		Mmax0:          cfg.M * 2,
		efConstruction: cfg.EfConstruction,
		efSearch:       cfg.EfSearch,
		ml:             1.0 / math.Log(float64(cfg.M)),
		distFunc:       distFunc,
	}
}

// candidate is a node index with a precomputed distance used in priority queues.
type candidate struct {
	index    int
	distance float32
}

// Insert adds a new vector to the index with the given ID and metadata.
func (idx *Index) Insert(id string, vector []float32, metadata map[string]string) error {
	if len(vector) != idx.dim {
		return fmt.Errorf("hnsw: vector dimension %d does not match index dimension %d", len(vector), idx.dim)
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()

	if _, exists := idx.idToIndex[id]; exists {
		return fmt.Errorf("hnsw: vector with id %q already exists", id)
	}

	// Generate random level for new node
	level := idx.randomLevel()

	node := &Node{
		ID:          id,
		Vector:      make([]float32, len(vector)),
		Metadata:    metadata,
		connections: make([][]int, level+1),
		level:       level,
	}
	copy(node.Vector, vector)
	for i := range node.connections {
		node.connections[i] = make([]int, 0)
	}

	nodeIndex := len(idx.nodes)
	idx.nodes = append(idx.nodes, node)
	idx.idToIndex[id] = nodeIndex

	// If this is the first node, set as entry point
	if idx.entryPoint == -1 {
		idx.entryPoint = nodeIndex
		idx.maxLevel = level
		return nil
	}

	// Find closest node at each layer from top to the node's level
	ep := idx.entryPoint
	epDist := idx.distFunc(vector, idx.nodes[ep].Vector)

	for lc := idx.maxLevel; lc > level; lc-- {
		ep, epDist = idx.searchLayer(vector, ep, epDist, 1, lc)
	}

	// Insert connections at each layer
	for lc := min(level, idx.maxLevel); lc >= 0; lc-- {
		neighbors := idx.searchLayerCandidates(vector, ep, epDist, idx.efConstruction, lc)

		// Select M best neighbors
		mMax := idx.Mmax
		if lc == 0 {
			mMax = idx.Mmax0
		}

		selectedNeighbors := idx.selectNeighbors(neighbors, mMax)

		// Add bidirectional connections
		node.connections[lc] = make([]int, len(selectedNeighbors))
		for i, n := range selectedNeighbors {
			node.connections[lc][i] = n.index
		}

		for _, n := range selectedNeighbors {
			neighbor := idx.nodes[n.index]
			neighbor.connections[lc] = append(neighbor.connections[lc], nodeIndex)

			// Shrink connections if needed
			if len(neighbor.connections[lc]) > mMax {
				neighbor.connections[lc] = idx.shrinkConnections(neighbor.connections[lc], n.index, mMax, lc)
			}
		}

		if len(neighbors) > 0 {
			ep = neighbors[0].index
			epDist = neighbors[0].distance
		}
	}

	// Update entry point if new level is higher
	if level > idx.maxLevel {
		idx.maxLevel = level
		idx.entryPoint = nodeIndex
	}

	return nil
}

// Search performs a KNN search and returns the k nearest neighbors.
func (idx *Index) Search(query []float32, k int) ([]SearchResult, error) {
	if len(query) != idx.dim {
		return nil, fmt.Errorf("hnsw: query dimension %d does not match index dimension %d", len(query), idx.dim)
	}

	idx.mu.RLock()
	defer idx.mu.RUnlock()

	if idx.entryPoint == -1 || len(idx.nodes) == 0 {
		return nil, nil
	}

	// Traverse from top layer to layer 1
	ep := idx.entryPoint
	epDist := idx.distFunc(query, idx.nodes[ep].Vector)

	for lc := idx.maxLevel; lc > 0; lc-- {
		ep, epDist = idx.searchLayer(query, ep, epDist, 1, lc)
	}

	// Search layer 0 with efSearch candidates
	candidates := idx.searchLayerCandidates(query, ep, epDist, max(idx.efSearch, k), 0)

	// Return top-k results
	if len(candidates) > k {
		candidates = candidates[:k]
	}

	results := make([]SearchResult, len(candidates))
	for i, c := range candidates {
		node := idx.nodes[c.index]
		results[i] = SearchResult{
			ID:       node.ID,
			Distance: c.distance,
			Metadata: node.Metadata,
		}
	}

	return results, nil
}

// SearchResult holds a single KNN search result.
type SearchResult struct {
	ID       string
	Distance float32
	Metadata map[string]string
}

// Len returns the number of vectors in the index.
func (idx *Index) Len() int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return len(idx.nodes)
}

// searchLayer greedily finds the nearest neighbor at a given layer.
func (idx *Index) searchLayer(query []float32, ep int, epDist float32, ef int, level int) (int, float32) {
	bestIdx := ep
	bestDist := epDist
	changed := true

	for changed {
		changed = false
		if level >= len(idx.nodes[bestIdx].connections) {
			break
		}
		for _, neighborIdx := range idx.nodes[bestIdx].connections[level] {
			dist := idx.distFunc(query, idx.nodes[neighborIdx].Vector)
			if dist < bestDist {
				bestDist = dist
				bestIdx = neighborIdx
				changed = true
			}
		}
	}

	return bestIdx, bestDist
}

// searchLayerCandidates searches a layer with a dynamic candidate list.
func (idx *Index) searchLayerCandidates(query []float32, ep int, epDist float32, ef int, level int) []candidate {
	visited := make(map[int]bool)
	visited[ep] = true

	candidates := []candidate{{index: ep, distance: epDist}}
	results := []candidate{{index: ep, distance: epDist}}

	for len(candidates) > 0 {
		// Pop closest candidate
		sort.Slice(candidates, func(i, j int) bool {
			return candidates[i].distance < candidates[j].distance
		})
		current := candidates[0]
		candidates = candidates[1:]

		// Get furthest result
		furthestResult := results[len(results)-1]
		if current.distance > furthestResult.distance && len(results) >= ef {
			break
		}

		// Explore neighbors
		if level < len(idx.nodes[current.index].connections) {
			for _, neighborIdx := range idx.nodes[current.index].connections[level] {
				if visited[neighborIdx] {
					continue
				}
				visited[neighborIdx] = true

				dist := idx.distFunc(query, idx.nodes[neighborIdx].Vector)
				if dist < furthestResult.distance || len(results) < ef {
					candidates = append(candidates, candidate{index: neighborIdx, distance: dist})
					results = append(results, candidate{index: neighborIdx, distance: dist})
					sort.Slice(results, func(i, j int) bool {
						return results[i].distance < results[j].distance
					})
					if len(results) > ef {
						results = results[:ef]
					}
				}
			}
		}
	}

	return results
}

// selectNeighbors selects the M closest neighbors from a candidate list.
func (idx *Index) selectNeighbors(candidates []candidate, m int) []candidate {
	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].distance < candidates[j].distance
	})
	if len(candidates) > m {
		return candidates[:m]
	}
	return candidates
}

// shrinkConnections reduces the connection list to the M closest nodes.
func (idx *Index) shrinkConnections(connections []int, nodeIdx int, m int, level int) []int {
	nodeVec := idx.nodes[nodeIdx].Vector
	type entry struct {
		idx  int
		dist float32
	}
	entries := make([]entry, len(connections))
	for i, connIdx := range connections {
		entries[i] = entry{
			idx:  connIdx,
			dist: idx.distFunc(nodeVec, idx.nodes[connIdx].Vector),
		}
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].dist < entries[j].dist
	})
	if len(entries) > m {
		entries = entries[:m]
	}
	result := make([]int, len(entries))
	for i, e := range entries {
		result[i] = e.idx
	}
	return result
}

// randomLevel generates a random level for a new node using an exponential distribution.
func (idx *Index) randomLevel() int {
	r := rand.Float64()
	level := int(-math.Log(r) * idx.ml)
	return level
}

// Serialize writes the index to an io.Writer for snapshotting.
func (idx *Index) Serialize(w io.Writer) error {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	// Write header
	if err := binary.Write(w, binary.LittleEndian, int32(idx.dim)); err != nil {
		return fmt.Errorf("hnsw: serialize dim: %w", err)
	}
	if err := binary.Write(w, binary.LittleEndian, int32(idx.M)); err != nil {
		return fmt.Errorf("hnsw: serialize M: %w", err)
	}
	if err := binary.Write(w, binary.LittleEndian, int32(idx.efConstruction)); err != nil {
		return fmt.Errorf("hnsw: serialize efConstruction: %w", err)
	}
	if err := binary.Write(w, binary.LittleEndian, int32(idx.efSearch)); err != nil {
		return fmt.Errorf("hnsw: serialize efSearch: %w", err)
	}
	if err := binary.Write(w, binary.LittleEndian, int32(idx.maxLevel)); err != nil {
		return fmt.Errorf("hnsw: serialize maxLevel: %w", err)
	}
	if err := binary.Write(w, binary.LittleEndian, int32(idx.entryPoint)); err != nil {
		return fmt.Errorf("hnsw: serialize entryPoint: %w", err)
	}

	// Write number of nodes
	numNodes := int32(len(idx.nodes))
	if err := binary.Write(w, binary.LittleEndian, numNodes); err != nil {
		return fmt.Errorf("hnsw: serialize numNodes: %w", err)
	}

	// Write each node
	for _, node := range idx.nodes {
		// Write ID length and ID
		idBytes := []byte(node.ID)
		if err := binary.Write(w, binary.LittleEndian, int32(len(idBytes))); err != nil {
			return err
		}
		if _, err := w.Write(idBytes); err != nil {
			return err
		}

		// Write vector
		if err := binary.Write(w, binary.LittleEndian, node.Vector); err != nil {
			return err
		}

		// Write metadata
		if err := binary.Write(w, binary.LittleEndian, int32(len(node.Metadata))); err != nil {
			return err
		}
		for k, v := range node.Metadata {
			kBytes := []byte(k)
			if err := binary.Write(w, binary.LittleEndian, int32(len(kBytes))); err != nil {
				return err
			}
			if _, err := w.Write(kBytes); err != nil {
				return err
			}
			vBytes := []byte(v)
			if err := binary.Write(w, binary.LittleEndian, int32(len(vBytes))); err != nil {
				return err
			}
			if _, err := w.Write(vBytes); err != nil {
				return err
			}
		}

		// Write level
		if err := binary.Write(w, binary.LittleEndian, int32(node.level)); err != nil {
			return err
		}

		// Write connections
		if err := binary.Write(w, binary.LittleEndian, int32(len(node.connections))); err != nil {
			return err
		}
		for _, conns := range node.connections {
			if err := binary.Write(w, binary.LittleEndian, int32(len(conns))); err != nil {
				return err
			}
			for _, c := range conns {
				if err := binary.Write(w, binary.LittleEndian, int32(c)); err != nil {
					return err
				}
			}
		}
	}

	return nil
}

// Deserialize reads the index from an io.Reader for snapshot restoration.
func (idx *Index) Deserialize(r io.Reader) error {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	// Read header
	var dim, m, efConst, efSearch, maxLvl, ep int32
	for _, ptr := range []*int32{&dim, &m, &efConst, &efSearch, &maxLvl, &ep} {
		if err := binary.Read(r, binary.LittleEndian, ptr); err != nil {
			return fmt.Errorf("hnsw: deserialize header: %w", err)
		}
	}

	idx.dim = int(dim)
	idx.M = int(m)
	idx.Mmax = int(m)
	idx.Mmax0 = int(m) * 2
	idx.efConstruction = int(efConst)
	idx.efSearch = int(efSearch)
	idx.maxLevel = int(maxLvl)
	idx.entryPoint = int(ep)
	idx.ml = 1.0 / math.Log(float64(idx.M))

	// Read number of nodes
	var numNodes int32
	if err := binary.Read(r, binary.LittleEndian, &numNodes); err != nil {
		return fmt.Errorf("hnsw: deserialize numNodes: %w", err)
	}

	idx.nodes = make([]*Node, numNodes)
	idx.idToIndex = make(map[string]int, numNodes)

	for i := int32(0); i < numNodes; i++ {
		node := &Node{}

		// Read ID
		var idLen int32
		if err := binary.Read(r, binary.LittleEndian, &idLen); err != nil {
			return err
		}
		idBytes := make([]byte, idLen)
		if _, err := io.ReadFull(r, idBytes); err != nil {
			return err
		}
		node.ID = string(idBytes)

		// Read vector
		node.Vector = make([]float32, idx.dim)
		if err := binary.Read(r, binary.LittleEndian, &node.Vector); err != nil {
			return err
		}

		// Read metadata
		var metaLen int32
		if err := binary.Read(r, binary.LittleEndian, &metaLen); err != nil {
			return err
		}
		node.Metadata = make(map[string]string, metaLen)
		for j := int32(0); j < metaLen; j++ {
			var kLen int32
			if err := binary.Read(r, binary.LittleEndian, &kLen); err != nil {
				return err
			}
			kBytes := make([]byte, kLen)
			if _, err := io.ReadFull(r, kBytes); err != nil {
				return err
			}
			var vLen int32
			if err := binary.Read(r, binary.LittleEndian, &vLen); err != nil {
				return err
			}
			vBytes := make([]byte, vLen)
			if _, err := io.ReadFull(r, vBytes); err != nil {
				return err
			}
			node.Metadata[string(kBytes)] = string(vBytes)
		}

		// Read level
		var level int32
		if err := binary.Read(r, binary.LittleEndian, &level); err != nil {
			return err
		}
		node.level = int(level)

		// Read connections
		var numLayers int32
		if err := binary.Read(r, binary.LittleEndian, &numLayers); err != nil {
			return err
		}
		node.connections = make([][]int, numLayers)
		for l := int32(0); l < numLayers; l++ {
			var numConns int32
			if err := binary.Read(r, binary.LittleEndian, &numConns); err != nil {
				return err
			}
			node.connections[l] = make([]int, numConns)
			for c := int32(0); c < numConns; c++ {
				var connIdx int32
				if err := binary.Read(r, binary.LittleEndian, &connIdx); err != nil {
					return err
				}
				node.connections[l][c] = int(connIdx)
			}
		}

		idx.nodes[i] = node
		idx.idToIndex[node.ID] = int(i)
	}

	return nil
}

// Delete removes a vector by ID from the index. Returns true if the vector was found and removed.
func (idx *Index) Delete(id string) bool {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	nodeIndex, exists := idx.idToIndex[id]
	if !exists {
		return false
	}

	// Remove connections from neighbors pointing to this node
	node := idx.nodes[nodeIndex]
	for level, conns := range node.connections {
		for _, neighborIdx := range conns {
			neighbor := idx.nodes[neighborIdx]
			if level < len(neighbor.connections) {
				newConns := make([]int, 0, len(neighbor.connections[level]))
				for _, c := range neighbor.connections[level] {
					if c != nodeIndex {
						newConns = append(newConns, c)
					}
				}
				neighbor.connections[level] = newConns
			}
		}
	}

	// Mark node as deleted (nil vector, cleared connections)
	node.Vector = nil
	node.connections = nil
	delete(idx.idToIndex, id)

	return true
}
