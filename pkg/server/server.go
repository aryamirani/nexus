// Package server implements the gRPC VectorService with Prometheus
// instrumentation for observability. It handles routing writes through
// the Raft leader and serving reads from the local HNSW index.
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"time"

	"github.com/aryamirani/nexus/pkg/consensus"
	"github.com/aryamirani/nexus/pkg/coordinator"
	"github.com/aryamirani/nexus/pkg/store"
	grpc_prometheus "github.com/grpc-ecosystem/go-grpc-prometheus"
	"github.com/hashicorp/go-hclog"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/reflection"
	"google.golang.org/grpc/status"
)

var (
	searchLatency = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "nexus_search_latency_seconds",
			Help:    "Latency of search queries in seconds",
			Buckets: []float64{0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0},
		},
		[]string{"status"},
	)

	insertLatency = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "nexus_insert_latency_seconds",
			Help:    "Latency of insert operations in seconds",
			Buckets: []float64{0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0},
		},
		[]string{"status"},
	)

	indexSize = prometheus.NewGauge(
		prometheus.GaugeOpts{
			Name: "nexus_index_size_total",
			Help: "Total number of vectors in the index",
		},
	)

	raftState = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Name: "nexus_raft_state",
			Help: "Current Raft state (0=follower, 1=candidate, 2=leader)",
		},
		[]string{"node_id"},
	)
)

func init() {
	prometheus.MustRegister(searchLatency, insertLatency, indexSize, raftState)
}

// GRPCServer wraps the gRPC server, Raft node, and coordinator.
type GRPCServer struct {
	grpcServer  *grpc.Server
	raftNode    *consensus.Node
	coordinator *coordinator.Coordinator
	logger      hclog.Logger
	nodeID      string
}

// NewGRPCServer creates a new gRPC server with Prometheus interceptors.
func NewGRPCServer(raftNode *consensus.Node, coord *coordinator.Coordinator, nodeID string, logger hclog.Logger) *GRPCServer {
	// Create gRPC server with Prometheus interceptors
	grpcServer := grpc.NewServer(
		grpc.StreamInterceptor(grpc_prometheus.StreamServerInterceptor),
		grpc.UnaryInterceptor(grpc_prometheus.UnaryServerInterceptor),
	)

	// Enable gRPC server reflection for debugging
	reflection.Register(grpcServer)

	// Initialize histogram metrics
	grpc_prometheus.EnableHandlingTimeHistogram()

	s := &GRPCServer{
		grpcServer:  grpcServer,
		raftNode:    raftNode,
		coordinator: coord,
		logger:      logger,
		nodeID:      nodeID,
	}

	return s
}

// Serve starts the gRPC server on the given address.
func (s *GRPCServer) Serve(addr string) error {
	lis, err := net.Listen("tcp", addr)
	if err != nil {
		return fmt.Errorf("listen: %w", err)
	}

	s.logger.Info("gRPC server listening", "addr", addr)
	return s.grpcServer.Serve(lis)
}

// ServeMetrics starts an HTTP server for Prometheus metrics.
func (s *GRPCServer) ServeMetrics(addr string) error {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.Handler())
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.Write([]byte("ok"))
	})

	s.logger.Info("metrics server listening", "addr", addr)
	return http.ListenAndServe(addr, mux)
}

// GracefulStop gracefully stops the gRPC server.
func (s *GRPCServer) GracefulStop() {
	s.grpcServer.GracefulStop()
}

// HandleInsert processes an insert request through Raft consensus.
func (s *GRPCServer) HandleInsert(ctx context.Context, id string, vector []float32, metadata map[string]string) error {
	start := time.Now()

	if !s.raftNode.IsLeader() {
		insertLatency.WithLabelValues("not_leader").Observe(time.Since(start).Seconds())
		return status.Error(codes.FailedPrecondition, fmt.Sprintf("not leader, leader is at %s", s.raftNode.LeaderAddr()))
	}

	cmd := store.Command{
		Type:     store.CmdInsert,
		ID:       id,
		Vector:   vector,
		Metadata: metadata,
	}

	data, err := json.Marshal(cmd)
	if err != nil {
		insertLatency.WithLabelValues("error").Observe(time.Since(start).Seconds())
		return status.Error(codes.Internal, fmt.Sprintf("marshal command: %v", err))
	}

	future := s.raftNode.Raft().Apply(data, 5*time.Second)
	if err := future.Error(); err != nil {
		insertLatency.WithLabelValues("error").Observe(time.Since(start).Seconds())
		return status.Error(codes.Internal, fmt.Sprintf("raft apply: %v", err))
	}

	if resp := future.Response(); resp != nil {
		if err, ok := resp.(error); ok {
			insertLatency.WithLabelValues("error").Observe(time.Since(start).Seconds())
			return status.Error(codes.Internal, err.Error())
		}
	}

	indexSize.Set(float64(s.raftNode.FSM().Len()))
	insertLatency.WithLabelValues("ok").Observe(time.Since(start).Seconds())
	return nil
}

// HandleSearch processes a search query from the local index.
func (s *GRPCServer) HandleSearch(ctx context.Context, vector []float32, k int) ([]store.SearchResultDTO, int64, error) {
	start := time.Now()

	results, err := s.raftNode.FSM().Search(vector, k)
	if err != nil {
		searchLatency.WithLabelValues("error").Observe(time.Since(start).Seconds())
		return nil, 0, status.Error(codes.Internal, fmt.Sprintf("search: %v", err))
	}

	latencyUs := time.Since(start).Microseconds()
	searchLatency.WithLabelValues("ok").Observe(time.Since(start).Seconds())

	dtos := make([]store.SearchResultDTO, len(results))
	for i, r := range results {
		dtos[i] = store.SearchResultDTO{
			ID:       r.ID,
			Distance: r.Distance,
			Metadata: r.Metadata,
		}
	}

	return dtos, latencyUs, nil
}

// HandleDelete processes a delete request through Raft consensus.
func (s *GRPCServer) HandleDelete(ctx context.Context, id string) error {
	if !s.raftNode.IsLeader() {
		return status.Error(codes.FailedPrecondition, fmt.Sprintf("not leader, leader is at %s", s.raftNode.LeaderAddr()))
	}

	cmd := store.Command{
		Type: store.CmdDelete,
		ID:   id,
	}

	data, err := json.Marshal(cmd)
	if err != nil {
		return status.Error(codes.Internal, fmt.Sprintf("marshal command: %v", err))
	}

	future := s.raftNode.Raft().Apply(data, 5*time.Second)
	if err := future.Error(); err != nil {
		return status.Error(codes.Internal, fmt.Sprintf("raft apply: %v", err))
	}

	indexSize.Set(float64(s.raftNode.FSM().Len()))
	return nil
}

// HandleJoin processes a join request to add a new voter to the cluster.
func (s *GRPCServer) HandleJoin(ctx context.Context, nodeID, raftAddr string) error {
	return s.raftNode.Join(nodeID, raftAddr)
}

// UpdateRaftStateMetric updates the Prometheus gauge for Raft state.
func (s *GRPCServer) UpdateRaftStateMetric() {
	state := s.raftNode.Raft().State()
	raftState.WithLabelValues(s.nodeID).Set(float64(state))
}
