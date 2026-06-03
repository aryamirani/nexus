// Package store implements the Raft FSM (Finite State Machine) for the
// Nexus vector database. It wraps the HNSW index and handles command
// application, snapshotting, and restoration.
package store

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"sync"

	"github.com/aryamirani/nexus/pkg/hnsw"
	"github.com/hashicorp/go-hclog"
	"github.com/hashicorp/raft"
)

// CommandType identifies the type of Raft log command.
type CommandType uint8

const (
	// CmdInsert inserts a new vector.
	CmdInsert CommandType = iota
	// CmdDelete deletes a vector by ID.
	CmdDelete
)

// Command is a Raft log entry that the FSM applies.
type Command struct {
	Type     CommandType       `json:"type"`
	ID       string            `json:"id"`
	Vector   []float32         `json:"vector,omitempty"`
	Metadata map[string]string `json:"metadata,omitempty"`
}

// FSM implements the raft.FSM interface, wrapping the HNSW index.
// It provides linearizable writes through Raft consensus and local
// reads from the in-memory index.
type FSM struct {
	mu     sync.RWMutex
	index  *hnsw.Index
	logger hclog.Logger
}

// NewFSM creates a new FSM with the given HNSW index configuration.
func NewFSM(cfg hnsw.Config, logger hclog.Logger) *FSM {
	return &FSM{
		index:  hnsw.NewIndex(cfg),
		logger: logger,
	}
}

// Apply is called by Raft when a log entry is committed. It applies
// the command to the HNSW index.
func (f *FSM) Apply(log *raft.Log) interface{} {
	var cmd Command
	if err := json.Unmarshal(log.Data, &cmd); err != nil {
		f.logger.Error("failed to unmarshal command", "error", err)
		return fmt.Errorf("unmarshal command: %w", err)
	}

	f.mu.Lock()
	defer f.mu.Unlock()

	switch cmd.Type {
	case CmdInsert:
		if err := f.index.Insert(cmd.ID, cmd.Vector, cmd.Metadata); err != nil {
			f.logger.Warn("insert failed", "id", cmd.ID, "error", err)
			return err
		}
		f.logger.Debug("inserted vector", "id", cmd.ID)
		return nil

	case CmdDelete:
		ok := f.index.Delete(cmd.ID)
		if !ok {
			f.logger.Warn("delete failed: not found", "id", cmd.ID)
			return fmt.Errorf("vector %q not found", cmd.ID)
		}
		f.logger.Debug("deleted vector", "id", cmd.ID)
		return nil

	default:
		return fmt.Errorf("unknown command type: %d", cmd.Type)
	}
}

// Snapshot returns an FSMSnapshot that captures the current state of
// the HNSW index. This acquires a read lock to capture a consistent
// snapshot of the index metadata. The heavy serialization work is
// deferred to the Persist() method, which runs asynchronously.
func (f *FSM) Snapshot() (raft.FSMSnapshot, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()

	// Serialize the index into a buffer while holding the read lock.
	// This ensures a consistent snapshot without blocking writes for
	// longer than necessary. The serialized data is then passed to
	// the FSMSnapshot for async persistence.
	var buf bytes.Buffer
	if err := f.index.Serialize(&buf); err != nil {
		return nil, fmt.Errorf("serialize index: %w", err)
	}

	f.logger.Info("snapshot captured", "size_bytes", buf.Len(), "num_vectors", f.index.Len())

	return &fsmSnapshot{
		data: buf.Bytes(),
	}, nil
}

// Restore replaces the current FSM state with a snapshot. This is
// called when a node joins the cluster or recovers from a crash.
// Instead of replaying potentially millions of Raft log entries,
// the node can instantly load the HNSW graph from the snapshot.
func (f *FSM) Restore(rc io.ReadCloser) error {
	defer rc.Close()

	f.mu.Lock()
	defer f.mu.Unlock()

	if err := f.index.Deserialize(rc); err != nil {
		return fmt.Errorf("restore index: %w", err)
	}

	f.logger.Info("snapshot restored", "num_vectors", f.index.Len())
	return nil
}

// Search performs a local KNN search against the in-memory index.
// This does not go through Raft consensus since reads are served
// from the local replica.
func (f *FSM) Search(query []float32, k int) ([]hnsw.SearchResult, error) {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.index.Search(query, k)
}

// Len returns the number of vectors in the index.
func (f *FSM) Len() int {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.index.Len()
}

// fsmSnapshot implements raft.FSMSnapshot. It holds the serialized
// index data and writes it to the sink during Persist().
type fsmSnapshot struct {
	data []byte
}

// Persist writes the snapshot data to the provided sink.
// This runs asynchronously from the main Raft loop, so it does
// not block incoming operations.
func (s *fsmSnapshot) Persist(sink raft.SnapshotSink) error {
	if _, err := sink.Write(s.data); err != nil {
		sink.Cancel()
		return fmt.Errorf("write snapshot: %w", err)
	}
	return sink.Close()
}

// Release is called when the snapshot is no longer needed.
func (s *fsmSnapshot) Release() {
	s.data = nil
}
