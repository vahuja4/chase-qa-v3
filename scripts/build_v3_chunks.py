"""
Build V3 Chunks — One-time preprocessing script

Splits each document into 2-3 semantic chunks (~500-800 tokens each)
and generates LLM contextual headers for each chunk.

Usage:
    python scripts/build_v3_chunks.py

Output:
    data/v3_chunks.json
"""

import json
import re
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from llm_client import chat_completion


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English."""
    return len(text) // 4


def find_heading_boundaries(text: str) -> list[int]:
    """Find positions of markdown-style headings or strong visual breaks."""
    boundaries = []
    lines = text.split('\n')
    pos = 0
    for line in lines:
        # Markdown headings
        if re.match(r'^#{1,3}\s+', line):
            boundaries.append(pos)
        # All-caps headings (common in Chase docs)
        elif line.strip() and line.strip().isupper() and len(line.strip()) > 5:
            boundaries.append(pos)
        # Numbered section headings like "1. Something" or "Step 1:"
        elif re.match(r'^\d+[\.\)]\s+[A-Z]', line.strip()):
            boundaries.append(pos)
        pos += len(line) + 1  # +1 for newline
    return boundaries


def find_paragraph_boundaries(text: str) -> list[int]:
    """Find positions of double-newline paragraph breaks."""
    boundaries = []
    for match in re.finditer(r'\n\s*\n', text):
        boundaries.append(match.start())
    return boundaries


def split_into_chunks(text: str, title: str, target_chunks: int = 3) -> list[str]:
    """
    Split document text into 2-3 semantic chunks.

    Strategy:
    1. Try heading boundaries first
    2. Fall back to paragraph boundaries
    3. Last resort: split by character count
    """
    total_tokens = estimate_tokens(text)

    # Very short docs: 1 chunk
    if total_tokens < 400:
        return [text]

    # Short docs: 2 chunks
    if total_tokens < 1200:
        target_chunks = 2

    # Find boundaries
    heading_bounds = find_heading_boundaries(text)
    para_bounds = find_paragraph_boundaries(text)

    # Use heading boundaries if we have enough
    boundaries = heading_bounds if len(heading_bounds) >= target_chunks else para_bounds

    if len(boundaries) < 2:
        # Not enough boundaries — split evenly by characters
        chunk_size = len(text) // target_chunks
        chunks = []
        for i in range(target_chunks):
            start = i * chunk_size
            if i == target_chunks - 1:
                end = len(text)
            else:
                # Find nearest paragraph break near the split point
                end = (i + 1) * chunk_size
                # Look for a paragraph break within 200 chars of the target
                best_break = None
                for pb in para_bounds:
                    if abs(pb - end) < 200:
                        best_break = pb
                        break
                if best_break is not None:
                    end = best_break
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
        return chunks if chunks else [text]

    # Split at boundary positions
    if target_chunks == 2:
        # Find the boundary closest to the middle
        mid = len(text) // 2
        best = min(boundaries, key=lambda b: abs(b - mid))
        chunk1 = text[:best].strip()
        chunk2 = text[best:].strip()
        chunks = [c for c in [chunk1, chunk2] if c]
        return chunks if chunks else [text]

    # 3 chunks: split at 1/3 and 2/3 boundaries
    third = len(text) // 3
    two_thirds = 2 * third

    best_first = min(boundaries, key=lambda b: abs(b - third))
    # For second boundary, only consider those after the first
    remaining = [b for b in boundaries if b > best_first + 100]
    if remaining:
        best_second = min(remaining, key=lambda b: abs(b - two_thirds))
    else:
        # Fall back to 2 chunks
        chunk1 = text[:best_first].strip()
        chunk2 = text[best_first:].strip()
        return [c for c in [chunk1, chunk2] if c] or [text]

    chunk1 = text[:best_first].strip()
    chunk2 = text[best_first:best_second].strip()
    chunk3 = text[best_second:].strip()
    chunks = [c for c in [chunk1, chunk2, chunk3] if c]
    return chunks if chunks else [text]


def generate_contextual_header(title: str, category: str, chunk_text: str, chunk_index: int, total_chunks: int) -> str:
    """Generate a 1-2 sentence contextual header for a chunk using LLM."""
    section_hint = ""
    if total_chunks >= 2:
        if chunk_index == 0:
            section_hint = "This is the introduction/overview section."
        elif chunk_index == total_chunks - 1:
            section_hint = "This is the practical/action section near the end."
        else:
            section_hint = "This is the details/body section."

    prompt = f"""Given this document titled '{title}' about {category}, write a 1-2 sentence context for the following excerpt.
The context should explain what document it's from and what this section covers.
{section_hint}

Excerpt (first 500 chars):
{chunk_text[:500]}

Respond with ONLY the contextual header (1-2 sentences, no quotes or formatting):"""

    result = chat_completion(
        messages=[
            {"role": "system", "content": "You write brief contextual descriptions for document chunks. Be specific about the content covered. Output only the description, nothing else."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=100,
        temperature=0
    )

    # Clean up response
    header = result.strip().strip('"').strip("'")
    # Remove any markdown or extra formatting
    header = re.sub(r'^```.*\n?', '', header)
    header = re.sub(r'\n?```$', '', header)
    return header


def build_chunks(documents_path: str = "data/documents_with_metadata.json", output_path: str = "data/v3_chunks.json", max_workers: int = 8):
    """Build chunks with contextual headers for all documents."""
    print(f"Loading documents from {documents_path}...")
    with open(documents_path) as f:
        documents = json.load(f)
    print(f"Loaded {len(documents)} documents")

    # Phase 1: Split all documents into chunks
    print("\n--- Phase 1: Splitting documents into chunks ---")
    all_chunks = []
    for doc in documents:
        doc_id = doc["doc_id"]
        title = doc["title"]
        category = doc["category"]
        text = doc["text"]

        chunks = split_into_chunks(text, title)

        for i, chunk_text in enumerate(chunks):
            all_chunks.append({
                "doc_id": doc_id,
                "chunk_index": i,
                "title": title,
                "category": category,
                "text": chunk_text,
                "char_count": len(chunk_text),
                "token_estimate": estimate_tokens(chunk_text),
                "total_chunks_in_doc": len(chunks),
                "contextual_header": None  # Filled in Phase 2
            })

    print(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
    print(f"Average tokens per chunk: {sum(c['token_estimate'] for c in all_chunks) // len(all_chunks)}")

    # Phase 2: Generate contextual headers in parallel
    print(f"\n--- Phase 2: Generating contextual headers ({len(all_chunks)} LLM calls) ---")
    start_time = time.time()
    completed = 0

    def generate_header_for_chunk(chunk):
        header = generate_contextual_header(
            chunk["title"],
            chunk["category"],
            chunk["text"],
            chunk["chunk_index"],
            chunk["total_chunks_in_doc"]
        )
        return chunk["doc_id"], chunk["chunk_index"], header

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(generate_header_for_chunk, chunk): chunk
            for chunk in all_chunks
        }

        for future in as_completed(futures):
            doc_id, chunk_index, header = future.result()
            # Find and update the chunk
            for chunk in all_chunks:
                if chunk["doc_id"] == doc_id and chunk["chunk_index"] == chunk_index:
                    chunk["contextual_header"] = header
                    break
            completed += 1
            if completed % 20 == 0 or completed == len(all_chunks):
                elapsed = time.time() - start_time
                print(f"  [{completed}/{len(all_chunks)}] {elapsed:.1f}s elapsed")

    total_time = time.time() - start_time
    print(f"\nGenerated {len(all_chunks)} contextual headers in {total_time:.1f}s")

    # Remove temporary fields
    for chunk in all_chunks:
        del chunk["total_chunks_in_doc"]

    # Save
    print(f"\nSaving to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(all_chunks, f, indent=2)

    print(f"Saved {len(all_chunks)} chunks to {output_path}")

    # Print stats
    categories = {}
    for chunk in all_chunks:
        cat = chunk["category"]
        categories[cat] = categories.get(cat, 0) + 1

    print(f"\nChunks per category:")
    for cat, count in sorted(categories.items()):
        print(f"  {cat}: {count}")

    return all_chunks


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build V3 chunks with contextual headers")
    parser.add_argument("--docs", default="data/documents_with_metadata.json",
                        help="Path to documents JSON (default: data/documents_with_metadata.json)")
    parser.add_argument("--output", "-o", default="data/v3_chunks.json",
                        help="Output path (default: data/v3_chunks.json)")
    parser.add_argument("--workers", "-w", type=int, default=8,
                        help="Max parallel workers (default: 8)")
    args = parser.parse_args()
    build_chunks(documents_path=args.docs, output_path=args.output, max_workers=args.workers)
