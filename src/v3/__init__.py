"""
V3 Pipeline - Embedding-Based RAG with Hybrid Retrieval

Fast pipeline targeting <10s latency using:
- EmbeddingGemma (google/embeddinggemma-300m) for semantic search
- BM25 for keyword matching
- Semantic chunking with contextual headers
- Simplified generation (no fact extraction, no ARQ)
"""
