package store

// SearchResultDTO is a data transfer object for search results
// used by the gRPC server layer.
type SearchResultDTO struct {
	ID       string
	Distance float32
	Metadata map[string]string
}
