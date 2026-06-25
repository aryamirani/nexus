FROM golang:1.22-alpine AS builder

RUN apk add --no-cache git

WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /nexus ./cmd/nexus

FROM alpine:3.19

RUN apk add --no-cache ca-certificates

COPY --from=builder /nexus /usr/local/bin/nexus

EXPOSE 50051 9090 7000

ENTRYPOINT ["/usr/local/bin/nexus"]
