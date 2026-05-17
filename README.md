# Nexus

**Distributed Vector Search Engine**

A highly available, billion-scale distributed vector database for AI embeddings, built with Go, gRPC, Raft consensus, SIMD-optimized similarity search, and Kubernetes-native deployment.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Client     │────▶│  Coordinator │────▶│  Shard 0     │
│  (gRPC)      │     │  (Router)    │────▶│  Shard 1     │
│              │     │              │────▶│  Shard N     │
└──────────────┘     └──────────────┘     └──────────────┘
                           │                    │
                     Consistent Hash       Raft Consensus
                     Scatter/Gather        HNSW Index
                                           Snapshots
```

## Features

- **Raft Consensus**: Fault-tolerant leader election and synchronized log replication across nodes using HashiCorp Raft.
- **HNSW Index**: Custom Hierarchical Navigable Small World graph for sub-10ms P99 KNN similarity queries.
- **SIMD Acceleration**: ARM NEON (Apple Silicon) and AVX2 (x86_64) assembly for vectorized dot product and distance calculations.
- **Consistent Hash Sharding**: Billion-scale vector partitioning across multiple Raft groups with scatter-gather search.
- **Snapshotting**: Periodic serialization of in-memory HNSW graphs for instant node recovery without full log replay.
- **Observability**: Prometheus metrics with gRPC interceptors for latency histograms, Raft elections, and index health.
- **Kubernetes Native**: StatefulSet deployment with headless services for Raft peer discovery.

## Quick Start

```bash
# Build
go build -o nexus ./cmd/nexus

# Run single node
./nexus --node-id node0 --raft-addr 127.0.0.1:7000 --grpc-addr 127.0.0.1:50051

# Run 3-node cluster
./nexus --node-id node0 --raft-addr 127.0.0.1:7000 --grpc-addr 127.0.0.1:50051 --join 127.0.0.1:7000
./nexus --node-id node1 --raft-addr 127.0.0.1:7001 --grpc-addr 127.0.0.1:50052 --join 127.0.0.1:7000
./nexus --node-id node2 --raft-addr 127.0.0.1:7002 --grpc-addr 127.0.0.1:50053 --join 127.0.0.1:7000
```

## Benchmarking

```bash
go test -bench=. -benchmem ./pkg/simd/
go test -bench=. -benchmem ./pkg/hnsw/
```

## Kubernetes Deployment

```bash
kubectl apply -f k8s/
```

## Project Structure

```
nexus/
├── cmd/nexus/              # Application entrypoint
├── pkg/
│   ├── coordinator/        # Consistent hash sharding & scatter-gather
│   ├── hnsw/               # HNSW index implementation
│   ├── raft/               # Raft consensus integration
│   ├── simd/               # SIMD-optimized distance functions
│   ├── store/              # FSM with snapshotting
│   └── server/             # gRPC server with Prometheus
├── proto/                  # Protocol Buffer definitions
├── k8s/                    # Kubernetes manifests
├── Dockerfile
├── Makefile
└── README.md
```

## License

MIT
