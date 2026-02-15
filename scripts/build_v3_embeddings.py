"""
Build V3 Embeddings — One-time preprocessing script

Embeds all chunks using the specified embedding model and saves to npz.

Usage:
    python scripts/build_v3_embeddings.py                  # uses active model (EMBEDDING_MODEL)
    python scripts/build_v3_embeddings.py --model mpnet     # use all-mpnet-base-v2
    python scripts/build_v3_embeddings.py --model minilm    # use all-MiniLM-L6-v2
    python scripts/build_v3_embeddings.py --model embeddinggemma  # use EmbeddingGemma (default)

Output:
    data/v3_embeddings.npz          (embeddinggemma)
    data/v3_embeddings_mpnet.npz    (mpnet)
    data/v3_embeddings_minilm.npz   (minilm)
"""

import argparse
import json
import sys
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from v3.embeddings import (
    MODELS, EMBEDDING_MODEL, get_model_config,
    embeddings_path_for, encode_docs,
)


def build_embeddings(
    model_key: str = None,
    chunks_path: str = "data/v3_chunks.json",
    output_path: str = None,
):
    """Embed all chunks with the specified model and save to npz."""
    key = model_key or EMBEDDING_MODEL
    config = get_model_config(key)
    out = output_path or embeddings_path_for(key)

    print(f"Model:  {key} ({config['hf_name']}, {config['dimensions']}-dim)")
    print(f"Output: {out}")

    print(f"\nLoading chunks from {chunks_path}...")
    with open(chunks_path) as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")

    # Build chunk_ids and doc_ids
    chunk_ids = [f"{c['doc_id']}_{c['chunk_index']}" for c in chunks]
    doc_ids = [c["doc_id"] for c in chunks]

    # Encode
    print(f"\nLoading {config['hf_name']}...")
    start = time.time()
    embeddings = encode_docs(chunks, model_key=key)
    total = time.time() - start
    print(f"Encoded {len(chunks)} chunks in {total:.1f}s ({len(chunks) / total:.1f} chunks/sec)")

    # Save
    print(f"\nSaving to {out}...")
    np.savez(
        out,
        embeddings=embeddings,
        chunk_ids=np.array(chunk_ids),
        doc_ids=np.array(doc_ids),
    )

    print(f"Saved embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")
    print(f"File size: {Path(out).stat().st_size / 1024:.1f} KB")

    return embeddings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build V3 chunk embeddings")
    parser.add_argument(
        "--model", "-m",
        choices=list(MODELS.keys()),
        default=None,
        help=f"Embedding model to use (default: {EMBEDDING_MODEL})",
    )
    parser.add_argument("--chunks", default="data/v3_chunks.json", help="Path to chunks JSON")
    parser.add_argument("--output", "-o", default=None, help="Override output path")
    args = parser.parse_args()

    build_embeddings(model_key=args.model, chunks_path=args.chunks, output_path=args.output)
