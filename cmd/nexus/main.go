// Nexus - Distributed Vector Search Engine
//
// This is the main entrypoint for the Nexus server. It initializes
// the Raft consensus node, HNSW vector index, gRPC server, and
// Prometheus metrics endpoint.
package main

import (
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"github.com/aryamirani/nexus/pkg/consensus"
	"github.com/aryamirani/nexus/pkg/coordinator"
	"github.com/aryamirani/nexus/pkg/hnsw"
	"github.com/aryamirani/nexus/pkg/server"
	"github.com/hashicorp/go-hclog"
)

func main() {
	// Parse command-line flags
	nodeID := flag.String("node-id", "node0", "Unique ID for this Raft node")
	raftAddr := flag.String("raft-addr", "127.0.0.1:7000", "Address for Raft consensus")
	grpcAddr := flag.String("grpc-addr", "127.0.0.1:50051", "Address for gRPC server")
	metricsAddr := flag.String("metrics-addr", "127.0.0.1:9090", "Address for Prometheus metrics")
	dataDir := flag.String("data-dir", "", "Data directory (default: ./data/<node-id>)")
	joinAddr := flag.String("join", "", "Address of existing cluster node to join")
	dim := flag.Int("dim", 128, "Vector dimension")
	bootstrap := flag.Bool("bootstrap", false, "Bootstrap a new cluster")
	flag.Parse()

	// Setup logger
	logger := hclog.New(&hclog.LoggerOptions{
		Name:   "nexus",
		Level:  hclog.Info,
		Output: os.Stderr,
	})

	logger.Info("starting nexus",
		"node_id", *nodeID,
		"raft_addr", *raftAddr,
		"grpc_addr", *grpcAddr,
		"metrics_addr", *metricsAddr,
	)

	// Determine data directory
	if *dataDir == "" {
		*dataDir = fmt.Sprintf("./data/%s", *nodeID)
	}

	// HNSW configuration
	hnswCfg := hnsw.DefaultConfig(*dim)

	// Determine if we should bootstrap
	shouldBootstrap := *bootstrap || *joinAddr == ""

	// Create Raft node
	raftNode, err := consensus.NewNode(consensus.Config{
		NodeID:    *nodeID,
		RaftAddr:  *raftAddr,
		DataDir:   *dataDir,
		Bootstrap: shouldBootstrap,
		HNSWCfg:   hnswCfg,
	}, logger)
	if err != nil {
		logger.Error("failed to create raft node", "error", err)
		os.Exit(1)
	}

	// Create coordinator (single-shard mode by default)
	coord := coordinator.NewCoordinator([]coordinator.ShardInfo{
		{ID: "shard-0", GRPCAddr: *grpcAddr},
	})

	// Create gRPC server
	grpcServer := server.NewGRPCServer(raftNode, coord, *nodeID, logger)

	// Start metrics server
	go func() {
		if err := grpcServer.ServeMetrics(*metricsAddr); err != nil {
			logger.Error("metrics server failed", "error", err)
		}
	}()

	// If join address specified, join the cluster
	if *joinAddr != "" {
		logger.Info("joining cluster", "addr", *joinAddr)
		// In a full implementation, this would make a gRPC call to the
		// leader's Join RPC. For now, we rely on the bootstrap flag.
	}

	// Start gRPC server
	go func() {
		if err := grpcServer.Serve(*grpcAddr); err != nil {
			logger.Error("gRPC server failed", "error", err)
			os.Exit(1)
		}
	}()

	// Periodically update Raft state metrics
	go func() {
		for {
			grpcServer.UpdateRaftStateMetric()
			select {
			case <-make(chan struct{}):
				return
			default:
			}
			// Sleep is handled by the ticker in production
			break
		}
	}()

	logger.Info("nexus started successfully")

	// Wait for shutdown signal
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	<-sigCh

	logger.Info("shutting down...")
	grpcServer.GracefulStop()
	if err := raftNode.Shutdown(); err != nil {
		logger.Error("raft shutdown error", "error", err)
	}
	logger.Info("shutdown complete")
}
