"""
Embedding generator for Chase Education chunks

Uses sentence-transformers to generate embeddings for retrieval.
"""

import json
import numpy as np
from pathlib import Path

from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"  # Fast, 384 dimensions


def generate_embeddings(
    chunks_path: str = "data/chunks.json",
    output_path: str = "data/embeddings.npy"
):
    """Generate embeddings for all chunks."""

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Loading chunks from {chunks_path}")
    with open(chunks_path) as f:
        chunks = json.load(f)

    texts = [chunk["text"] for chunk in chunks]
    print(f"Encoding {len(texts)} chunks...")

    # Generate embeddings with normalization for cosine similarity
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32
    )

    # Save as numpy array
    np.save(output_path, embeddings)

    return embeddings, chunks


def main():
    print("Generating embeddings for chunks...\n")

    embeddings, chunks = generate_embeddings()

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"  Total chunks: {len(chunks)}")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  Embedding dtype: {embeddings.dtype}")

    # Stats by category
    by_category = {}
    for chunk in chunks:
        cat = chunk["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    print(f"\nChunks per category:")
    for cat, count in sorted(by_category.items()):
        print(f"  {cat}: {count}")

    # Verify files exist
    print(f"\nOutput files:")
    for path in ["data/chunks.json", "data/embeddings.npy"]:
        p = Path(path)
        if p.exists():
            size = p.stat().st_size
            print(f"  ✓ {path} ({size:,} bytes)")
        else:
            print(f"  ✗ {path} NOT FOUND")

    # Quick sanity check: embeddings are normalized
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nEmbedding norms (should be ~1.0): min={norms.min():.4f}, max={norms.max():.4f}")


if __name__ == "__main__":
    main()
