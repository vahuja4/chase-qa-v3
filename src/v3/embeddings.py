"""
EmbeddingGemma Utilities for V3 Pipeline

Handles loading pre-computed embeddings, encoding queries,
and computing cosine similarity.

Uses google/embeddinggemma-300m (768-dim, 2K context).
"""

import numpy as np
from dotenv import load_dotenv

load_dotenv()


# Singleton model instance
_model = None
_embeddings_cache = None


def _get_model():
    """Lazy-load EmbeddingGemma model (singleton)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("google/embeddinggemma-300m")
    return _model


def load_embeddings(path: str = "data/v3_embeddings.npz") -> dict:
    """
    Load pre-computed chunk embeddings.

    Returns:
        {
            "embeddings": np.ndarray (N, 768),
            "chunk_ids": list of str ("doc_000_0", "doc_000_1", ...),
            "doc_ids": list of str ("doc_000", "doc_000", ...),
        }
    """
    global _embeddings_cache
    if _embeddings_cache is not None:
        return _embeddings_cache

    data = np.load(path, allow_pickle=True)
    _embeddings_cache = {
        "embeddings": data["embeddings"],
        "chunk_ids": data["chunk_ids"].tolist(),
        "doc_ids": data["doc_ids"].tolist(),
    }
    return _embeddings_cache


def encode_query(query: str) -> np.ndarray:
    """
    Encode a query using EmbeddingGemma with search prefix.

    Uses the task prefix format: "task: search result | query: {text}"

    Returns:
        np.ndarray of shape (768,), normalized
    """
    model = _get_model()
    # EmbeddingGemma query format
    text = f"task: search result | query: {query}"
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding


def cosine_similarity(query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between query and all chunk vectors.

    Both inputs should be L2-normalized (which they are from SentenceTransformer
    with normalize_embeddings=True), so dot product = cosine similarity.

    Args:
        query_vec: shape (768,)
        chunk_vecs: shape (N, 768)

    Returns:
        np.ndarray of shape (N,) with similarity scores
    """
    return np.dot(chunk_vecs, query_vec)
