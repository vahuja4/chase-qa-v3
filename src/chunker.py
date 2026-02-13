"""
Chunker for Chase Education articles

Splits articles into overlapping chunks suitable for embedding and retrieval.
"""

import json
import re
from pathlib import Path


# Rough approximation: 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4
TARGET_TOKENS = 300
OVERLAP_TOKENS = 50

TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN  # ~1200 chars
OVERLAP_CHARS = OVERLAP_TOKENS * CHARS_PER_TOKEN  # ~200 chars


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving the delimiter."""
    # Split on sentence-ending punctuation followed by space or newline
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs."""
    paragraphs = re.split(r'\n\n+', text)
    return [p.strip() for p in paragraphs if p.strip()]


def chunk_text(text: str, target_chars: int = TARGET_CHARS, overlap_chars: int = OVERLAP_CHARS) -> list[str]:
    """
    Split text into overlapping chunks at natural boundaries.

    Strategy:
    1. Split into paragraphs
    2. Accumulate paragraphs until target size
    3. If a paragraph is too large, split it by sentences
    4. Apply overlap by including end of previous chunk
    """
    if len(text) <= target_chars:
        return [text]

    paragraphs = split_into_paragraphs(text)
    chunks = []
    current_chunk = []
    current_length = 0

    for para in paragraphs:
        para_length = len(para)

        # If paragraph itself is larger than target, split by sentences
        if para_length > target_chars:
            # First, save current chunk if any
            if current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = []
                current_length = 0

            # Split large paragraph by sentences
            sentences = split_into_sentences(para)
            sentence_chunk = []
            sentence_length = 0

            for sentence in sentences:
                if sentence_length + len(sentence) > target_chars and sentence_chunk:
                    chunks.append(' '.join(sentence_chunk))
                    # Keep overlap from end
                    overlap_text = ' '.join(sentence_chunk)
                    if len(overlap_text) > overlap_chars:
                        # Find sentence boundary within overlap region
                        overlap_sentences = []
                        overlap_len = 0
                        for s in reversed(sentence_chunk):
                            if overlap_len + len(s) <= overlap_chars:
                                overlap_sentences.insert(0, s)
                                overlap_len += len(s) + 1
                            else:
                                break
                        sentence_chunk = overlap_sentences
                        sentence_length = sum(len(s) for s in sentence_chunk)
                    else:
                        sentence_chunk = []
                        sentence_length = 0

                sentence_chunk.append(sentence)
                sentence_length += len(sentence) + 1

            if sentence_chunk:
                current_chunk = [' '.join(sentence_chunk)]
                current_length = sentence_length

        # Normal case: accumulate paragraphs
        elif current_length + para_length > target_chars and current_chunk:
            chunks.append('\n\n'.join(current_chunk))

            # Apply overlap: keep end of previous chunk
            overlap_text = '\n\n'.join(current_chunk)
            if len(overlap_text) > overlap_chars:
                # Take last paragraph(s) that fit in overlap
                overlap_paras = []
                overlap_len = 0
                for p in reversed(current_chunk):
                    if overlap_len + len(p) <= overlap_chars:
                        overlap_paras.insert(0, p)
                        overlap_len += len(p) + 2
                    else:
                        break
                current_chunk = overlap_paras + [para]
                current_length = overlap_len + para_length
            else:
                current_chunk = [para]
                current_length = para_length
        else:
            current_chunk.append(para)
            current_length += para_length + 2  # +2 for \n\n

    # Don't forget the last chunk
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))

    return chunks


def create_chunk_id(category: str, subcategory: str, slug: str, index: int) -> str:
    """Create a unique chunk identifier."""
    parts = [category or "general", subcategory or "misc", slug or "article", f"{index:03d}"]
    return "_".join(parts)


def process_articles(input_path: str = "data/articles.json", output_path: str = "data/chunks.json"):
    """Process all articles into chunks with metadata."""

    with open(input_path) as f:
        articles = json.load(f)

    all_chunks = []

    for article in articles:
        text = article["body"]
        chunks = chunk_text(text)

        for i, chunk_text_content in enumerate(chunks):
            chunk = {
                "chunk_id": create_chunk_id(
                    article["category"],
                    article["subcategory"],
                    article["slug"],
                    i
                ),
                "text": chunk_text_content,
                "url": article["url"],
                "title": article["title"],
                "category": article["category"],
                "subcategory": article["subcategory"],
                "slug": article["slug"],
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            all_chunks.append(chunk)

    # Save chunks
    with open(output_path, "w") as f:
        json.dump(all_chunks, f, indent=2)

    return all_chunks


def main():
    print("Processing articles into chunks...\n")

    chunks = process_articles()

    print(f"Total chunks created: {len(chunks)}")

    # Stats by category
    by_category = {}
    for chunk in chunks:
        cat = chunk["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    print("\nChunks per category:")
    for cat, count in sorted(by_category.items()):
        print(f"  {cat}: {count}")

    # Chunk size stats
    lengths = [len(c["text"]) for c in chunks]
    print(f"\nChunk sizes:")
    print(f"  Min: {min(lengths):,} chars")
    print(f"  Max: {max(lengths):,} chars")
    print(f"  Avg: {sum(lengths) // len(lengths):,} chars")

    # Sample chunks
    print("\n" + "="*60)
    print("SAMPLE CHUNKS:")
    for chunk in chunks[:2]:
        print(f"\n[{chunk['chunk_id']}]")
        print(f"Title: {chunk['title']}")
        print(f"Chunk {chunk['chunk_index']+1}/{chunk['total_chunks']}")
        print(f"Text preview: {chunk['text'][:200]}...")

    print(f"\nSaved to data/chunks.json")


if __name__ == "__main__":
    main()
