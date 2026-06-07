// Package consensus provides the Raft node setup and management for
// the Nexus distributed vector database.
package consensus

import (
	"fmt"
	"net"
	"os"
	"path/filepath"
	"time"

	"github.com/aryamirani/nexus/pkg/hnsw"
	"github.com/aryamirani/nexus/pkg/store"
	"github.com/hashicorp/go-hclog"
	"github.com/hashicorp/raft"
	raftboltdb "github.com/hashicorp/raft-boltdb/v2"
)

// Config holds configuration for a Raft node.
type Config struct {
	NodeID    string
	RaftAddr  string
	DataDir   string
	Bootstrap bool
	HNSWCfg   hnsw.Config
}

// Node wraps a HashiCorp Raft instance with the Nexus FSM.
type Node struct {
	raft   *raft.Raft
	fsm    *store.FSM
	config Config
	logger hclog.Logger
}

// NewNode creates and starts a new Raft node.
func NewNode(cfg Config, logger hclog.Logger) (*Node, error) {
	// Create the FSM
	fsm := store.NewFSM(cfg.HNSWCfg, logger)

	// Raft configuration
	raftConfig := raft.DefaultConfig()
	raftConfig.LocalID = raft.ServerID(cfg.NodeID)
	raftConfig.Logger = logger
	raftConfig.SnapshotInterval = 30 * time.Second
	raftConfig.SnapshotThreshold = 1024

	// Create data directory
	if err := os.MkdirAll(cfg.DataDir, 0755); err != nil {
		return nil, fmt.Errorf("create data dir: %w", err)
	}

	// Setup Raft transport
	addr, err := net.ResolveTCPAddr("tcp", cfg.RaftAddr)
	if err != nil {
		return nil, fmt.Errorf("resolve addr: %w", err)
	}

	transport, err := raft.NewTCPTransport(cfg.RaftAddr, addr, 3, 10*time.Second, os.Stderr)
	if err != nil {
		return nil, fmt.Errorf("create transport: %w", err)
	}

	// Create the BoltDB log store and stable store
	boltDB, err := raftboltdb.NewBoltStore(filepath.Join(cfg.DataDir, "raft.db"))
	if err != nil {
		return nil, fmt.Errorf("create bolt store: %w", err)
	}

	// Create the snapshot store
	snapshotStore, err := raft.NewFileSnapshotStore(cfg.DataDir, 2, os.Stderr)
	if err != nil {
		return nil, fmt.Errorf("create snapshot store: %w", err)
	}

	// Create the Raft instance
	r, err := raft.NewRaft(raftConfig, fsm, boltDB, boltDB, snapshotStore, transport)
	if err != nil {
		return nil, fmt.Errorf("create raft: %w", err)
	}

	// Bootstrap if this is the first node
	if cfg.Bootstrap {
		configuration := raft.Configuration{
			Servers: []raft.Server{
				{
					ID:      raft.ServerID(cfg.NodeID),
					Address: raft.ServerAddress(cfg.RaftAddr),
				},
			},
		}
		r.BootstrapCluster(configuration)
	}

	node := &Node{
		raft:   r,
		fsm:    fsm,
		config: cfg,
		logger: logger,
	}

	return node, nil
}

// Raft returns the underlying Raft instance.
func (n *Node) Raft() *raft.Raft {
	return n.raft
}

// FSM returns the Raft FSM for local reads.
func (n *Node) FSM() *store.FSM {
	return n.fsm
}

// IsLeader returns true if this node is the current Raft leader.
func (n *Node) IsLeader() bool {
	return n.raft.State() == raft.Leader
}

// LeaderAddr returns the address of the current leader.
func (n *Node) LeaderAddr() string {
	addr, _ := n.raft.LeaderWithID()
	return string(addr)
}

// Join adds a voter to the Raft cluster. Only the leader can do this.
func (n *Node) Join(nodeID, addr string) error {
	if !n.IsLeader() {
		return fmt.Errorf("not leader")
	}

	configFuture := n.raft.GetConfiguration()
	if err := configFuture.Error(); err != nil {
		return fmt.Errorf("get configuration: %w", err)
	}

	for _, srv := range configFuture.Configuration().Servers {
		if srv.ID == raft.ServerID(nodeID) || srv.Address == raft.ServerAddress(addr) {
			if srv.ID == raft.ServerID(nodeID) && srv.Address == raft.ServerAddress(addr) {
				n.logger.Info("node already member", "node_id", nodeID, "addr", addr)
				return nil
			}
			// Remove the existing node first
			removeFuture := n.raft.RemoveServer(srv.ID, 0, 0)
			if err := removeFuture.Error(); err != nil {
				return fmt.Errorf("remove existing node: %w", err)
			}
		}
	}

	addFuture := n.raft.AddVoter(raft.ServerID(nodeID), raft.ServerAddress(addr), 0, 0)
	if err := addFuture.Error(); err != nil {
		return fmt.Errorf("add voter: %w", err)
	}

	n.logger.Info("node joined", "node_id", nodeID, "addr", addr)
	return nil
}

// Shutdown gracefully shuts down the Raft node.
func (n *Node) Shutdown() error {
	f := n.raft.Shutdown()
	return f.Error()
}
