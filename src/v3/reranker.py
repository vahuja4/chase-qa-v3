"""
Cross-Encoder Reranker for V3 Pipeline

Reranks hybrid retrieval candidates using a cross-encoder that jointly
encodes query+document pairs with full bidirectional attention. This
catches relevance signals that embedding similarity and BM25 miss —
especially when documents share vocabulary but differ in meaning.

Uses ibm-granite/granite-embedding-reranker-english-r2 (149M params, ~300 MB):
- ModernBERT backbone (US-origin, non-Chinese)
- 8K token context (no truncation needed for our chunks)
- Outputs sigmoid scores in [0, 1] (not raw logits)
- ~2s for 10 candidates on Apple Silicon (MPS fp16)
- Apache 2.0 license
"""

from sentence_transformers import CrossEncoder

# Lazy-loaded singleton (same pattern as EmbeddingGemma in embeddings.py)
_reranker = None

MODEL_NAME = "ibm-granite/granite-embedding-reranker-english-r2"

# Max chars to send to the reranker. Granite supports 8K tokens (~32K chars)
# but latency scales quadratically with sequence length. Our chunks with
# contextual headers average ~2500 chars. Truncating to 2000 keeps latency
# manageable (~2-3s for 10 docs) while still giving Granite much more context
# than MiniLM's 512-token limit.
MAX_RERANK_CHARS = 2000


def _load_reranker():
    """Load cross-encoder model (cached after first call)."""
    global _reranker
    if _reranker is not None:
        return _reranker
    _reranker = CrossEncoder(MODEL_NAME)
    return _reranker


def rerank_multi(sub_queries: list, documents: list, doc_subquery_map: dict, top_k: int = 6) -> list:
    """
    Rerank documents per sub-query, then merge scores.

    Instead of scoring all docs against the full original query (which penalizes
    docs that are only relevant to PART of a multi-hop question), this scores
    each doc against the sub-query that retrieved it. For docs retrieved by
    multiple sub-queries, we take the max cross-encoder score.

    Args:
        sub_queries: List of sub-queries from decomposer
        documents: List of doc dicts with at least 'doc_id', 'title', 'text'
        doc_subquery_map: Mapping of doc_id → sub-query that best retrieved it
        top_k: Maximum number of documents to return

    Returns:
        List of (doc_dict, cross_encoder_score) tuples, sorted by score descending.
    """
    if not documents:
        return []

    model = _load_reranker()

    # Group docs by their best sub-query
    subquery_docs = {}
    for doc in documents:
        sq = doc_subquery_map.get(doc["doc_id"], sub_queries[0])
        subquery_docs.setdefault(sq, []).append(doc)

    # Score each group against its sub-query
    doc_scores = {}  # doc_id → max score
    doc_refs = {}    # doc_id → doc dict
    for sq, docs in subquery_docs.items():
        pairs = [(sq, doc["text"][:MAX_RERANK_CHARS]) for doc in docs]
        scores = model.predict(pairs)
        for doc, score in zip(docs, scores):
            doc_id = doc["doc_id"]
            doc_refs[doc_id] = doc
            if doc_id not in doc_scores or float(score) > doc_scores[doc_id]:
                doc_scores[doc_id] = float(score)

    # Sort by score descending
    sorted_ids = sorted(doc_scores, key=doc_scores.get, reverse=True)[:top_k]
    return [(doc_refs[did], doc_scores[did]) for did in sorted_ids]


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

    pairs = [(query, doc["text"][:MAX_RERANK_CHARS]) for doc in documents]

    # Score all pairs in one batch
    scores = model.predict(pairs)

    # Pair scores with documents and sort
    scored = list(zip(documents, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:top_k]
