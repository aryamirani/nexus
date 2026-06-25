.PHONY: build test bench proto clean docker

BINARY=nexus
VERSION=0.1.0

build:
	go build -ldflags="-s -w" -o bin/$(BINARY) ./cmd/nexus

test:
	go test -v -race -count=1 ./...

bench:
	go test -bench=. -benchmem ./pkg/simd/ ./pkg/hnsw/

proto:
	protoc --go_out=. --go_opt=paths=source_relative \
		--go-grpc_out=. --go-grpc_opt=paths=source_relative \
		proto/nexus.proto

clean:
	rm -rf bin/ data/

docker:
	docker build -t $(BINARY):$(VERSION) .

run:
	go run ./cmd/nexus --node-id node0 --bootstrap

run-cluster:
	@echo "Starting 3-node cluster..."
	go run ./cmd/nexus --node-id node0 --raft-addr 127.0.0.1:7000 --grpc-addr 127.0.0.1:50051 --metrics-addr 127.0.0.1:9090 --bootstrap &
	sleep 2
	go run ./cmd/nexus --node-id node1 --raft-addr 127.0.0.1:7001 --grpc-addr 127.0.0.1:50052 --metrics-addr 127.0.0.1:9091 --join 127.0.0.1:7000 &
	sleep 1
	go run ./cmd/nexus --node-id node2 --raft-addr 127.0.0.1:7002 --grpc-addr 127.0.0.1:50053 --metrics-addr 127.0.0.1:9092 --join 127.0.0.1:7000 &
