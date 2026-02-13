"""
Build V3 Embeddings — One-time preprocessing script

Embeds all chunks using google/embeddinggemma-300m and saves to npz.

Usage:
    python scripts/build_v3_embeddings.py

Output:
    data/v3_embeddings.npz
"""

import json
import os
import sys
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def build_embeddings(
    chunks_path: str = "data/v3_chunks.json",
    output_path: str = "data/v3_embeddings.npz",
    batch_size: int = 32
):
    """Embed all chunks with EmbeddingGemma and save to npz."""
    from sentence_transformers import SentenceTransformer

    print(f"Loading chunks from {chunks_path}...")
    with open(chunks_path) as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")

    # Build embedding inputs with document-style prefix
    print("\nPreparing embedding inputs...")
    texts = []
    chunk_ids = []
    doc_ids = []

    for chunk in chunks:
        # Use document embedding format for EmbeddingGemma
        header = chunk.get("contextual_header", "")
        text_input = f"title: {chunk['title']} | text: {header}\n{chunk['text']}"
        texts.append(text_input)
        chunk_ids.append(f"{chunk['doc_id']}_{chunk['chunk_index']}")
        doc_ids.append(chunk["doc_id"])

    # Load model
    print("\nLoading google/embeddinggemma-300m...")
    start = time.time()
    model = SentenceTransformer("google/embeddinggemma-300m")
    print(f"Model loaded in {time.time() - start:.1f}s")

    # Encode in batches
    print(f"\nEncoding {len(texts)} chunks (batch_size={batch_size})...")
    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    encode_time = time.time() - start
    print(f"Encoded in {encode_time:.1f}s ({len(texts) / encode_time:.1f} chunks/sec)")

    # Save
    print(f"\nSaving to {output_path}...")
    np.savez(
        output_path,
        embeddings=embeddings,
        chunk_ids=np.array(chunk_ids),
        doc_ids=np.array(doc_ids)
    )

    print(f"Saved embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")
    print(f"File size: {Path(output_path).stat().st_size / 1024:.1f} KB")

    return embeddings


if __name__ == "__main__":
    build_embeddings()
