"""
Embedding Utilities for V3 Pipeline

Pluggable embedding model support. Configure via EMBEDDING_MODEL.

Supported models:
  embeddinggemma  — google/embeddinggemma-300m (768-dim, needs HF_TOKEN)
  mpnet           — all-mpnet-base-v2 (768-dim, 512 token limit)
  minilm          — all-MiniLM-L6-v2 (384-dim, 256 token limit)
"""

import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()


# ── Model registry ──────────────────────────────────────────────────
MODELS = {
    "embeddinggemma": {
        "hf_name": "google/embeddinggemma-300m",
        "dimensions": 768,
        "query_prefix": "task: search result | query: ",
        "doc_format": "title: {title} | text: {header}\n{text}",
    },
    "mpnet": {
        "hf_name": "sentence-transformers/all-mpnet-base-v2",
        "dimensions": 768,
        "query_prefix": "",
        "doc_format": "{title}: {header}\n{text}",
    },
    "minilm": {
        "hf_name": "sentence-transformers/all-MiniLM-L6-v2",
        "dimensions": 384,
        "query_prefix": "",
        "doc_format": "{title}: {header}\n{text}",
    },
}

# ── Active model (set EMBEDDING_MODEL env var to switch) ────────────
# Options: embeddinggemma (best quality, needs HF_TOKEN), minilm (fastest, no auth), mpnet (balanced)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "embeddinggemma")


def get_model_config(model_key: str = None) -> dict:
    """Get config for the given model key (defaults to EMBEDDING_MODEL)."""
    key = model_key or EMBEDDING_MODEL
    if key not in MODELS:
        raise ValueError(f"Unknown embedding model '{key}'. Available: {list(MODELS.keys())}")
    return MODELS[key]


def embeddings_path_for(model_key: str = None) -> str:
    """Return the npz path for the given model key."""
    key = model_key or EMBEDDING_MODEL
    if key == "embeddinggemma":
        return "data/v3_embeddings.npz"
    return f"data/v3_embeddings_{key}.npz"


# ── Singleton model instance ────────────────────────────────────────
_model = None
_model_key = None
_embeddings_cache = {}


def _get_model(model_key: str = None):
    """Lazy-load embedding model (singleton, reloads if model_key changes)."""
    global _model, _model_key
    key = model_key or EMBEDDING_MODEL
    if _model is not None and _model_key == key:
        return _model
    from sentence_transformers import SentenceTransformer
    config = get_model_config(key)
    _model = SentenceTransformer(config["hf_name"])
    _model_key = key
    return _model


def load_embeddings(path: str = None) -> dict:
    """
    Load pre-computed chunk embeddings.

    Args:
        path: Explicit npz path, or None to derive from EMBEDDING_MODEL.

    Returns:
        {
            "embeddings": np.ndarray (N, dim),
            "chunk_ids": list of str,
            "doc_ids": list of str,
        }
    """
    if path is None:
        path = embeddings_path_for()

    if path in _embeddings_cache:
        return _embeddings_cache[path]

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Embeddings file not found: {path}\n"
            f"Active model: {EMBEDDING_MODEL}\n"
            f"Run: EMBEDDING_MODEL={EMBEDDING_MODEL} python scripts/build_v3_embeddings.py --model {EMBEDDING_MODEL}"
        )

    data = np.load(path, allow_pickle=True)
    result = {
        "embeddings": data["embeddings"],
        "chunk_ids": data["chunk_ids"].tolist(),
        "doc_ids": data["doc_ids"].tolist(),
    }
    _embeddings_cache[path] = result
    return result


def encode_query(query: str, model_key: str = None) -> np.ndarray:
    """
    Encode a query using the active embedding model.

    Returns:
        np.ndarray of shape (dim,), normalized.
    """
    key = model_key or EMBEDDING_MODEL
    config = get_model_config(key)
    model = _get_model(key)
    text = config["query_prefix"] + query
    return model.encode(text, normalize_embeddings=True)


def encode_docs(chunks: list, model_key: str = None) -> np.ndarray:
    """
    Encode document chunks for building embeddings.

    Each chunk dict must have 'title', 'text', and optionally 'contextual_header'.

    Returns:
        np.ndarray of shape (N, dim), normalized.
    """
    key = model_key or EMBEDDING_MODEL
    config = get_model_config(key)
    model = _get_model(key)

    texts = []
    for chunk in chunks:
        header = chunk.get("contextual_header", "")
        text = config["doc_format"].format(
            title=chunk["title"],
            header=header,
            text=chunk["text"],
        )
        texts.append(text)

    return model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)


def cosine_similarity(query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between query and all chunk vectors.

    Both inputs should be L2-normalized, so dot product = cosine similarity.
    """
    return np.dot(chunk_vecs, query_vec)
