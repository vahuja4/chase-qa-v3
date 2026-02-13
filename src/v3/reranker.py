"""
Cross-Encoder Reranker for V3 Pipeline

Reranks hybrid retrieval candidates using a cross-encoder that jointly
encodes query+document pairs with full bidirectional attention. This
catches relevance signals that embedding similarity and BM25 miss —
especially when documents share vocabulary but differ in meaning.

Uses cross-encoder/ms-marco-MiniLM-L-6-v2 (22M params, ~80 MB):
- ~60ms for 10 candidates on CPU
- Trained on MS MARCO passage ranking
- No Chinese-origin model components
"""

from sentence_transformers import CrossEncoder

# Lazy-loaded singleton (same pattern as EmbeddingGemma in embeddings.py)
_reranker = None

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _load_reranker():
    """Load cross-encoder model (cached after first call)."""
    global _reranker
    if _reranker is not None:
        return _reranker
    _reranker = CrossEncoder(MODEL_NAME)
    return _reranker


def rerank(query: str, documents: list, top_k: int = 6) -> list:
    """
    Rerank documents using cross-encoder relevance scores.

    Args:
        query: User's question
        documents: List of doc dicts with at least 'doc_id', 'title', 'text'
        top_k: Maximum number of documents to return

    Returns:
        List of (doc_dict, cross_encoder_score) tuples, sorted by score descending.
    """
    if not documents:
        return []

    model = _load_reranker()

    # Build query-document pairs for the cross-encoder.
    # Truncate doc text to ~512 tokens (~2000 chars) to keep latency low.
    # MiniLM has a 512 token limit anyway, so longer text is wasted.
    MAX_RERANK_CHARS = 1500
    pairs = [(query, doc["text"][:MAX_RERANK_CHARS]) for doc in documents]

    # Score all pairs in one batch
    scores = model.predict(pairs)

    # Pair scores with documents and sort
    scored = list(zip(documents, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:top_k]
