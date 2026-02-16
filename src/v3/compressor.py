"""
Context Compressor for V3 Pipeline

Adapted from EXIT (Hwang et al., ACL 2025 Findings) — context-aware
extractive compression. Each chunk is split into sentences, and the LLM
classifies each sentence as useful or not *while seeing the full chunk
as context*. This preserves contextual dependencies that independent
sentence evaluation would miss.

Key differences from EXIT's fine-tuned Gemma approach:
- We use Claude Haiku (already in our stack) instead of a fine-tuned model
- We batch all sentences from one chunk into a single LLM call (EXIT does
  one forward pass per sentence but it's a local model; we need to minimize
  API round-trips)
- One Haiku call per chunk, all chunks in parallel → ~1-2s wall-clock

Reference: https://github.com/ThisIsHwang/EXIT
"""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_client import chat_completion

# Sentence splitter — lightweight, no model download needed.
# Falls back to regex if spacy unavailable.
_nlp = None

def _split_sentences(text: str) -> list[str]:
    """Split text into sentences. Uses spacy if available, else regex."""
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm",
                              disable=["tok2vec", "tagger", "parser",
                                       "attribute_ruler", "lemmatizer", "ner"])
            _nlp.enable_pipe("senter")
        except Exception:
            _nlp = "regex"

    if _nlp == "regex":
        # Fallback: split on sentence-ending punctuation
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in parts if s.strip()]

    return [sent.text.strip() for sent in _nlp(text).sents if sent.text.strip()]


COMPRESS_SYSTEM = """You are a sentence classifier for a financial Q&A system. You will be given a query, a full document passage for context, and a numbered list of sentences from that passage.

For each sentence, decide: is this sentence useful for answering the query?

A sentence is useful if it:
- Directly answers or partially answers the query
- Provides supporting context needed to understand an answer (definitions, conditions, exceptions, examples)
- Contains related details that add nuance or completeness (alternatives, risks, eligibility criteria, steps)

A sentence is NOT useful only if it is clearly about a different topic with no connection to the query.

When in doubt, mark the sentence as useful.

Reply with ONLY the numbers of the useful sentences, comma-separated. Example: 1,2,4,5,7"""


def _classify_sentences(
    query: str, sentences: list[str], full_text: str, model: str
) -> set[int]:
    """
    Classify sentences against a single query. Returns set of kept 0-based indices.

    Sends one Haiku call with the query, full passage context, and numbered sentences.
    Shared by both EXIT (_compress_one) and DGCC (compress_contexts_dgcc).
    """
    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))

    user_msg = f"""Query: {query}

Full passage (for context):
{full_text}

Sentences to classify:
{numbered}

Useful sentence numbers:"""

    messages = [
        {"role": "system", "content": COMPRESS_SYSTEM},
        {"role": "user", "content": user_msg},
    ]

    try:
        response = chat_completion(messages, max_tokens=100, temperature=0, model=model)
    except Exception:
        return set()

    # Parse comma-separated numbers
    kept_indices = set()
    for token in re.findall(r'\d+', response):
        idx = int(token) - 1  # 1-indexed → 0-indexed
        if 0 <= idx < len(sentences):
            kept_indices.add(idx)

    return kept_indices


def _compress_one(query: str, chunk_doc: dict, model: str) -> dict | None:
    """Compress a single chunk via per-sentence classification. Returns compressed doc."""
    sentences = _split_sentences(chunk_doc["text"])
    if not sentences:
        return chunk_doc

    kept_indices = _classify_sentences(query, sentences, chunk_doc["text"], model)

    # If LLM kept nothing or returned garbage, keep all (fallback)
    if not kept_indices:
        return chunk_doc

    kept_text = " ".join(sentences[i] for i in sorted(kept_indices))
    return {
        "doc_id": chunk_doc["doc_id"],
        "title": chunk_doc["title"],
        "text": kept_text,
    }


def compress_contexts(
    query: str,
    chunk_docs: list,
    model: str = "claude-haiku",
) -> tuple[list, dict]:
    """
    Compress reranked chunks by per-sentence classification (EXIT-style).

    Each chunk is split into sentences. A single Haiku call classifies all
    sentences in the chunk as useful/not-useful while seeing the full chunk
    as context. All chunks are processed in parallel.

    Args:
        query: User's question (effective_query after rewriting)
        chunk_docs: List of dicts with doc_id, title, text
        model: LLM model key (default claude-haiku)

    Returns:
        (compressed_docs, compression_stats)
    """
    if not chunk_docs:
        return [], {"original_chars": 0, "compressed_chars": 0, "ratio": 1.0, "chunks_dropped": 0}

    original_chars = sum(len(d["text"]) for d in chunk_docs)

    # Run all chunks in parallel
    compressed = [None] * len(chunk_docs)
    with ThreadPoolExecutor(max_workers=len(chunk_docs)) as executor:
        futures = {
            executor.submit(_compress_one, query, doc, model): i
            for i, doc in enumerate(chunk_docs)
        }
        for future in as_completed(futures):
            idx = futures[future]
            compressed[idx] = future.result()

    # _compress_one always returns a doc (fallback to original on failure),
    # so no None filtering needed. Count chunks where text actually changed.
    compressed_docs = [d for d in compressed if d is not None]
    chunks_dropped = len(chunk_docs) - len(compressed_docs)

    # Should not happen, but just in case
    if not compressed_docs:
        compressed_docs = chunk_docs
        chunks_dropped = 0

    compressed_chars = sum(len(d["text"]) for d in compressed_docs)
    ratio = round(compressed_chars / original_chars, 3) if original_chars > 0 else 1.0

    stats = {
        "original_chars": original_chars,
        "compressed_chars": compressed_chars,
        "ratio": ratio,
        "chunks_dropped": chunks_dropped,
    }

    return compressed_docs, stats


def compress_contexts_dgcc(
    query: str,
    sub_queries: list[str],
    chunk_docs: list,
    model: str = "claude-haiku",
) -> tuple[list, dict]:
    """
    DGCC — Decomposed-query Guided Context Compression.

    Like EXIT, each chunk is split into sentences and classified by Haiku.
    Unlike EXIT, each sentence is classified against EACH sub-query independently.
    A sentence is kept if it passes ANY sub-query (union).

    For single-hop queries (1 sub-query), the result is identical to EXIT.

    All (chunk × sub-query) classification calls run in parallel via a single
    flat ThreadPoolExecutor — with 6 chunks × 3 sub-queries = 18 concurrent
    Haiku calls, wall-clock stays ~1-2s.

    Args:
        query: Original effective_query (used for stats only)
        sub_queries: List of sub-queries from decomposer (1-3)
        chunk_docs: List of dicts with doc_id, title, text
        model: LLM model key (default claude-haiku)

    Returns:
        (compressed_docs, compression_stats)
    """
    if not chunk_docs:
        return [], {
            "method": "dgcc", "original_chars": 0, "compressed_chars": 0,
            "ratio": 1.0, "chunks_dropped": 0, "sub_queries_used": 0,
        }

    original_chars = sum(len(d["text"]) for d in chunk_docs)

    # Pre-split sentences for each chunk (avoid re-splitting per sub-query)
    chunk_sentences = [_split_sentences(doc["text"]) for doc in chunk_docs]

    # Flat list of (chunk_idx, sub_query_idx) tasks
    tasks = []
    for ci in range(len(chunk_docs)):
        if not chunk_sentences[ci]:
            continue
        for qi in range(len(sub_queries)):
            tasks.append((ci, qi))

    # Run all (chunk × sub-query) calls in parallel
    # Key: (chunk_idx, sub_query_idx) → set of kept indices
    results = {}
    with ThreadPoolExecutor(max_workers=max(len(tasks), 1)) as executor:
        futures = {}
        for ci, qi in tasks:
            future = executor.submit(
                _classify_sentences,
                sub_queries[qi],
                chunk_sentences[ci],
                chunk_docs[ci]["text"],
                model,
            )
            futures[future] = (ci, qi)

        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception:
                results[key] = set()

    # Union kept indices across all sub-queries per chunk
    compressed = []
    for ci, doc in enumerate(chunk_docs):
        sentences = chunk_sentences[ci]
        if not sentences:
            compressed.append(doc)
            continue

        union_kept = set()
        for qi in range(len(sub_queries)):
            union_kept |= results.get((ci, qi), set())

        # Fallback: if union is empty, keep original
        if not union_kept:
            compressed.append(doc)
            continue

        kept_text = " ".join(sentences[i] for i in sorted(union_kept))
        compressed.append({
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "text": kept_text,
        })

    compressed_chars = sum(len(d["text"]) for d in compressed)
    ratio = round(compressed_chars / original_chars, 3) if original_chars > 0 else 1.0

    stats = {
        "method": "dgcc",
        "original_chars": original_chars,
        "compressed_chars": compressed_chars,
        "ratio": ratio,
        "chunks_dropped": 0,
        "sub_queries_used": len(sub_queries),
    }

    return compressed, stats
