"""
Hybrid Retriever for V3 Pipeline

Combines embedding cosine similarity with BM25 keyword matching,
then maps chunks back to parent documents.

Uses dynamic cutoff to avoid passing noisy/irrelevant documents to the
generator. Instead of always returning a fixed top_k, the retriever
applies two independent filters and takes the stricter result:

  1. Score-gap detection: finds the largest drop between consecutive doc
     scores. If the drop exceeds `gap_threshold`, only docs above the
     gap are kept. Catches clear "elbow" patterns (e.g., 1 great doc
     followed by 5 mediocre ones).

  2. Relative threshold: only keeps docs scoring within `score_ratio` of
     the top doc's score. Catches smooth decay patterns where gap
     detection has no clear elbow to find.

The stricter of the two is used, with a floor of `min_docs` (default 1)
to guarantee the generator always receives at least one document.

"""

import json
import numpy as np
from rank_bm25 import BM25Okapi

from v3.embeddings import load_embeddings, encode_query, cosine_similarity, embeddings_path_for


# Cached BM25 index and chunk data
_bm25_index = None
_chunks_data = None


_STOPWORDS = frozenset({
    'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'she', 'it', 'they',
    'them', 'a', 'an', 'the', 'and', 'or', 'but', 'if', 'in', 'on', 'at',
    'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
    'would', 'could', 'should', 'can', 'may', 'might', 'shall', 'not', 'no',
    'so', 'what', 'how', 'when', 'where', 'who', 'which', 'that', 'this',
    'these', 'those', 'am', 'than', 'just', 'also', 'very', 'too', 'much',
    'some', 'any', 'all', 'each', 'about', 'up', 'out', 'into', 'over',
    'after', 'before', 'between', 'under', 'again', 'then', 'here', 'there',
    'its', 'his', 'her', 'their', 'our', 'as', 'an', 'such',
})


def _tokenize(text: str) -> list:
    """Whitespace tokenizer with stopword removal for BM25."""
    return [w for w in text.lower().split() if w not in _STOPWORDS]


def _load_chunks(chunks_path: str = "data/v3_chunks.json") -> list:
    """Load chunk data (cached)."""
    global _chunks_data
    if _chunks_data is not None:
        return _chunks_data
    with open(chunks_path) as f:
        _chunks_data = json.load(f)
    return _chunks_data


def _get_bm25(chunks: list) -> BM25Okapi:
    """Build or return cached BM25 index over chunks."""
    global _bm25_index
    if _bm25_index is not None:
        return _bm25_index

    corpus = [_tokenize(chunk["text"]) for chunk in chunks]
    _bm25_index = BM25Okapi(corpus)
    return _bm25_index


def _dynamic_cutoff(
    sorted_docs: list,
    min_docs: int = 1,
    gap_threshold: float = 0.15,
    score_ratio: float = 0.5,
    confidence_threshold: float = 0.85
) -> tuple:
    """
    Dynamically determine how many documents to keep based on score distribution.

    Applies two independent filters and takes the stricter (fewer docs) result:

    1. Score-gap filter: Walk the sorted scores and find the largest drop between
       consecutive docs. If that drop exceeds `gap_threshold`, only keep docs
       above the gap. This catches "elbow" patterns where a few docs are clearly
       relevant and the rest are noise.

       Example:
         Scores: [0.92, 0.88, 0.45, 0.42, 0.38, 0.35]
         Gaps:         0.04  0.43  0.03  0.04  0.03
                             ^^^^
         Biggest gap (0.43) at position 2 → gap filter keeps top 2.

    2. Relative threshold filter: Only keep docs scoring >= `score_ratio` * top_score.
       This catches smooth decay patterns where there's no single big gap but
       the bottom docs are still clearly worse than the top.

       Example:
         Scores: [0.92, 0.88, 0.45, 0.42, 0.38, 0.35]
         Cutoff: 0.92 * 0.5 = 0.46
         Docs above cutoff: 2 → ratio filter keeps top 2.

    The final count is: max(min_docs, min(gap_count, ratio_count))
    - min(gap_count, ratio_count): take the stricter of the two filters
    - max(min_docs, ...): guarantee at least `min_docs` are always returned

    Additionally, a **confidence check** flags queries where even the best doc is
    a weak match. The combined score (0.6*emb + 0.4*bm25, both min-max normalized)
    reflects how strongly the top doc matches compared to the full candidate pool.
    For focused queries (PMI, car-before-house), the top score is ~0.95-1.0. For
    vague queries ("i am so wasteful"), the top score drops to ~0.6-0.82 because
    no single doc dominates both embedding and BM25 signals. Note that min-max
    normalization inflates scores when the category pool is small (e.g., banking
    only = ~30 chunks), so the threshold must be set higher than you'd expect.
    When the top score is below `confidence_threshold`, we flag
    `low_confidence=True` so the pipeline can ask a clarifying question instead
    of generating a noisy answer.

    Args:
        sorted_docs: List of (doc_id, score) tuples, descending by score.
        min_docs: Minimum number of docs to return regardless of scores.
        gap_threshold: Minimum score drop to trigger gap-based cutoff.
        score_ratio: Fraction of top score used as the relative threshold.
        confidence_threshold: If top doc scores below this, flag low_confidence.

    Returns:
        (filtered_docs, cutoff_info) where cutoff_info has debug details.
    """
    if len(sorted_docs) <= 1:
        top = sorted_docs[0][1] if sorted_docs else 0
        return sorted_docs, {
            "method": "trivial",
            "kept": len(sorted_docs),
            "low_confidence": top < confidence_threshold,
            "top_score": round(top, 4),
        }

    scores = [score for _, score in sorted_docs]
    top_score = scores[0]

    # --- Confidence check ---
    # A low top score means no doc strongly matched the query on both signals
    # (embedding similarity AND keyword overlap). This typically happens with
    # vague/emotional queries like "i am so wasteful" where the user's intent
    # doesn't map cleanly to any document. The pipeline should ask for
    # clarification rather than generate a diluted answer from weak matches.
    low_confidence = top_score < confidence_threshold

    # --- Filter 1: Score-gap detection ---
    # Find the position of the largest drop between consecutive scores.
    # If no gap exceeds the threshold, gap_count = len (keep all).
    max_gap = 0.0
    max_gap_pos = len(scores)  # default: no cutoff
    for i in range(len(scores) - 1):
        gap = scores[i] - scores[i + 1]
        if gap > max_gap:
            max_gap = gap
            max_gap_pos = i + 1  # keep docs 0..i (i+1 docs total)

    # Only apply gap cutoff if the biggest gap is meaningful
    gap_count = max_gap_pos if max_gap >= gap_threshold else len(scores)

    # --- Filter 2: Relative threshold ---
    # Keep docs scoring at least score_ratio * top_score.
    cutoff_score = top_score * score_ratio
    ratio_count = sum(1 for s in scores if s >= cutoff_score)

    # --- Combine: take the stricter filter, but guarantee min_docs ---
    final_count = max(min_docs, min(gap_count, ratio_count))

    # Determine which filter was the binding constraint (for debugging)
    if final_count == min_docs and min_docs > min(gap_count, ratio_count):
        method = "min_floor"
    elif gap_count <= ratio_count:
        method = "score_gap"
    else:
        method = "relative_threshold"

    cutoff_info = {
        "method": method,
        "kept": final_count,
        "total_candidates": len(sorted_docs),
        "low_confidence": low_confidence,
        "gap_count": gap_count,
        "max_gap": round(max_gap, 4),
        "max_gap_position": max_gap_pos,
        "ratio_count": ratio_count,
        "cutoff_score": round(cutoff_score, 4),
        "top_score": round(top_score, 4),
        "confidence_threshold": confidence_threshold,
    }

    return sorted_docs[:final_count], cutoff_info


def retrieve(
    query: str,
    documents: list,
    categories: list = None,
    top_k: int = 6,
    embedding_weight: float = 0.8,
    skip_cutoff: bool = False,
    chunks_path: str = "data/v3_chunks.json",
    embeddings_path: str = None
) -> tuple:
    """
    Hybrid retrieval: embedding + BM25 on chunks, then map to parent docs.

    Args:
        query: User's question
        documents: Full document list (for mapping chunk→doc)
        categories: Filter chunks to these categories (or None for all)
        top_k: Number of documents to return
        embedding_weight: Weight for embedding scores (BM25 gets 1 - this)
        chunks_path: Path to v3_chunks.json
        embeddings_path: Path to v3_embeddings.npz

    Returns:
        (list of doc dicts, debug_info dict)
    """
    # Load data
    chunks = _load_chunks(chunks_path)
    emb_data = load_embeddings(embeddings_path or embeddings_path_for())
    embeddings_matrix = emb_data["embeddings"]
    chunk_doc_ids = emb_data["doc_ids"]

    # Build category filter mask
    if categories:
        category_set = set(categories)
        mask = np.array([chunk["category"] in category_set for chunk in chunks])
    else:
        mask = np.ones(len(chunks), dtype=bool)

    # Embedding scores
    query_vec = encode_query(query)
    emb_scores = cosine_similarity(query_vec, embeddings_matrix)

    # BM25 scores
    bm25 = _get_bm25(chunks)
    bm25_scores = bm25.get_scores(_tokenize(query))

    # Normalize scores to [0, 1] within the filtered set
    filtered_emb = emb_scores.copy()
    filtered_bm25 = bm25_scores.copy()

    # Zero out non-matching categories
    filtered_emb[~mask] = -1
    filtered_bm25[~mask] = 0

    # Normalize embedding scores (min-max within filtered)
    emb_valid = filtered_emb[mask]
    if len(emb_valid) > 0:
        emb_min, emb_max = emb_valid.min(), emb_valid.max()
        if emb_max > emb_min:
            norm_emb = (filtered_emb - emb_min) / (emb_max - emb_min)
        else:
            norm_emb = np.zeros_like(filtered_emb)
        norm_emb[~mask] = 0
    else:
        norm_emb = np.zeros_like(filtered_emb)

    # Normalize BM25 scores
    bm25_valid = filtered_bm25[mask]
    bm25_max = bm25_valid.max() if len(bm25_valid) > 0 else 0
    if bm25_max > 0:
        norm_bm25 = filtered_bm25 / bm25_max
    else:
        norm_bm25 = np.zeros_like(filtered_bm25)
    norm_bm25[~mask] = 0

    # Weighted fusion
    bm25_weight = 1.0 - embedding_weight
    combined = embedding_weight * norm_emb + bm25_weight * norm_bm25

    # Chunk→Doc aggregation: for each doc, take max chunk score
    doc_scores = {}
    doc_best_chunks = {}
    for idx in range(len(chunks)):
        if not mask[idx]:
            continue
        doc_id = chunk_doc_ids[idx]
        score = float(combined[idx])
        if doc_id not in doc_scores or score > doc_scores[doc_id]:
            doc_scores[doc_id] = score
            doc_best_chunks[doc_id] = {
                "chunk_id": f"{doc_id}_{chunks[idx]['chunk_index']}",
                "chunk_index": chunks[idx]["chunk_index"],
                "score": score,
                "emb_score": float(emb_scores[idx]),
                "bm25_score": float(bm25_scores[idx]),
                "contextual_header": chunks[idx].get("contextual_header", ""),
                "text": chunks[idx]["text"]
            }

    # Sort docs by score, take top_k as the initial candidate pool
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # Dynamic cutoff: prune the candidate pool based on score distribution.
    # When skip_cutoff=True (e.g., because a reranker will rescore candidates),
    # return the full top_k pool and let the caller apply cutoff after reranking.
    if skip_cutoff:
        cutoff_info = {"method": "skipped", "kept": len(sorted_docs)}
    else:
        sorted_docs, cutoff_info = _dynamic_cutoff(sorted_docs)
    selected_doc_ids = [doc_id for doc_id, _ in sorted_docs]

    # Collect ALL chunks for selected docs (not just best per doc)
    selected_set = set(selected_doc_ids)
    all_doc_chunks = {}
    for idx in range(len(chunks)):
        if not mask[idx]:
            continue
        doc_id = chunk_doc_ids[idx]
        if doc_id in selected_set:
            if doc_id not in all_doc_chunks:
                all_doc_chunks[doc_id] = []
            all_doc_chunks[doc_id].append({
                "chunk_id": f"{doc_id}_{chunks[idx]['chunk_index']}",
                "chunk_index": chunks[idx]["chunk_index"],
                "score": float(combined[idx]),
                "emb_score": float(emb_scores[idx]),
                "bm25_score": float(bm25_scores[idx]),
                "contextual_header": chunks[idx].get("contextual_header", ""),
                "text": chunks[idx]["text"]
            })
    for doc_id in all_doc_chunks:
        all_doc_chunks[doc_id].sort(key=lambda c: c["chunk_index"])

    # Top N chunks by raw score (chunk-level candidate strategy, no doc aggregation)
    all_chunk_scores = []
    for idx in range(len(chunks)):
        if not mask[idx]:
            continue
        all_chunk_scores.append((idx, float(combined[idx])))
    all_chunk_scores.sort(key=lambda x: -x[1])
    top_chunks_raw = []
    for idx, score in all_chunk_scores[:25]:
        top_chunks_raw.append({
            "chunk_id": f"{chunk_doc_ids[idx]}_{chunks[idx]['chunk_index']}",
            "doc_id": chunk_doc_ids[idx],
            "chunk_index": chunks[idx]["chunk_index"],
            "score": score,
            "emb_score": float(emb_scores[idx]),
            "bm25_score": float(bm25_scores[idx]),
            "contextual_header": chunks[idx].get("contextual_header", ""),
            "text": chunks[idx]["text"]
        })

    # Map back to full document objects
    doc_map = {d["doc_id"]: d for d in documents}
    result_docs = [doc_map[did] for did in selected_doc_ids if did in doc_map]

    # Debug info — includes cutoff details so we can trace why docs were kept/dropped
    debug_info = {
        "total_chunks": len(chunks),
        "filtered_chunks": int(mask.sum()),
        "cutoff": cutoff_info,
        "all_doc_chunks": all_doc_chunks,
        "top_chunks_raw": top_chunks_raw,
        "top_chunks": [
            {
                "doc_id": doc_id,
                "score": round(score, 4),
                "best_chunk": doc_best_chunks.get(doc_id, {})
            }
            for doc_id, score in sorted_docs
        ]
    }

    return result_docs, debug_info


def retrieve_multi(
    queries: list,
    documents: list,
    categories: list = None,
    top_k: int = 10,
    embedding_weight: float = 0.8,
    chunks_path: str = "data/v3_chunks.json",
    embeddings_path: str = None
) -> tuple:
    """
    Retrieve for multiple sub-queries and merge results.

    Runs embedding+BM25 retrieval for each sub-query independently, then
    merges candidates by taking the max score per doc across all sub-queries.
    This expands the candidate pool so the cross-encoder can find relevant
    docs that no single query would surface alone.

    Args:
        queries: List of sub-queries (from decomposer)
        documents: Full document corpus
        categories: Category filter
        top_k: Total docs to return from merged pool
        embedding_weight: Weight for embedding vs BM25
        chunks_path: Path to chunks JSON
        embeddings_path: Path to embeddings NPZ

    Returns:
        (list of doc dicts, debug_info dict)
    """
    if len(queries) <= 1:
        # Single query — use normal retrieval
        return retrieve(
            queries[0], documents, categories=categories,
            top_k=top_k, embedding_weight=embedding_weight,
            skip_cutoff=True,
            chunks_path=chunks_path, embeddings_path=embeddings_path
        )

    # Load shared data once
    chunks = _load_chunks(chunks_path)
    emb_data = load_embeddings(embeddings_path or embeddings_path_for())
    embeddings_matrix = emb_data["embeddings"]
    chunk_doc_ids = emb_data["doc_ids"]
    bm25 = _get_bm25(chunks)

    # Build category mask once
    if categories:
        category_set = set(categories)
        mask = np.array([chunk["category"] in category_set for chunk in chunks])
    else:
        mask = np.ones(len(chunks), dtype=bool)

    # Merged doc scores: doc_id → max score across all sub-queries
    merged_doc_scores = {}
    merged_best_chunks = {}
    doc_best_subquery = {}  # doc_id → sub-query that gave it the highest score
    per_query_debug = []

    # Track per-chunk max scores across sub-queries (for chunk-level reranking)
    merged_chunk_scores = {}   # (doc_id, chunk_index) → max score
    merged_chunk_data = {}     # (doc_id, chunk_index) → chunk dict
    chunk_best_subquery = {}   # (doc_id, chunk_index) → sub-query

    for sq in queries:
        # Embedding scores for this sub-query
        query_vec = encode_query(sq)
        emb_scores = cosine_similarity(query_vec, embeddings_matrix)

        # BM25 scores for this sub-query
        bm25_scores = bm25.get_scores(_tokenize(sq))

        # Normalize within filtered set
        filtered_emb = emb_scores.copy()
        filtered_bm25 = bm25_scores.copy()
        filtered_emb[~mask] = -1
        filtered_bm25[~mask] = 0

        emb_valid = filtered_emb[mask]
        if len(emb_valid) > 0:
            emb_min, emb_max = emb_valid.min(), emb_valid.max()
            if emb_max > emb_min:
                norm_emb = (filtered_emb - emb_min) / (emb_max - emb_min)
            else:
                norm_emb = np.zeros_like(filtered_emb)
            norm_emb[~mask] = 0
        else:
            norm_emb = np.zeros_like(filtered_emb)

        bm25_valid = filtered_bm25[mask]
        bm25_max = bm25_valid.max() if len(bm25_valid) > 0 else 0
        if bm25_max > 0:
            norm_bm25 = filtered_bm25 / bm25_max
        else:
            norm_bm25 = np.zeros_like(filtered_bm25)
        norm_bm25[~mask] = 0

        bm25_weight = 1.0 - embedding_weight
        combined = embedding_weight * norm_emb + bm25_weight * norm_bm25

        # Chunk→Doc aggregation for this sub-query
        sq_doc_scores = {}
        sq_best_chunks = {}
        for idx in range(len(chunks)):
            if not mask[idx]:
                continue
            doc_id = chunk_doc_ids[idx]
            score = float(combined[idx])
            if doc_id not in sq_doc_scores or score > sq_doc_scores[doc_id]:
                sq_doc_scores[doc_id] = score
                sq_best_chunks[doc_id] = {
                    "chunk_id": f"{doc_id}_{chunks[idx]['chunk_index']}",
                    "chunk_index": chunks[idx]["chunk_index"],
                    "score": score,
                    "emb_score": float(emb_scores[idx]),
                    "bm25_score": float(bm25_scores[idx]),
                    "contextual_header": chunks[idx].get("contextual_header", ""),
                    "text": chunks[idx]["text"]
                }

        # Track per-chunk max scores across sub-queries
        for idx in range(len(chunks)):
            if not mask[idx]:
                continue
            doc_id = chunk_doc_ids[idx]
            chunk_index = chunks[idx]["chunk_index"]
            score = float(combined[idx])
            key = (doc_id, chunk_index)
            if key not in merged_chunk_scores or score > merged_chunk_scores[key]:
                merged_chunk_scores[key] = score
                merged_chunk_data[key] = {
                    "chunk_id": f"{doc_id}_{chunk_index}",
                    "chunk_index": chunk_index,
                    "score": score,
                    "emb_score": float(emb_scores[idx]),
                    "bm25_score": float(bm25_scores[idx]),
                    "contextual_header": chunks[idx].get("contextual_header", ""),
                    "text": chunks[idx]["text"]
                }
                chunk_best_subquery[key] = sq

        # Track top docs per sub-query for debug
        sq_top = sorted(sq_doc_scores.items(), key=lambda x: x[1], reverse=True)[:6]
        per_query_debug.append({
            "sub_query": sq,
            "top_docs": [{"doc_id": did, "score": round(s, 4)} for did, s in sq_top]
        })

        # Merge into global pool: keep max score per doc
        for doc_id, score in sq_doc_scores.items():
            if doc_id not in merged_doc_scores or score > merged_doc_scores[doc_id]:
                merged_doc_scores[doc_id] = score
                merged_best_chunks[doc_id] = sq_best_chunks[doc_id]
                doc_best_subquery[doc_id] = sq

    # Sort merged pool and take top_k
    sorted_docs = sorted(merged_doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    selected_doc_ids = [doc_id for doc_id, _ in sorted_docs]

    # Map to full docs
    doc_map = {d["doc_id"]: d for d in documents}
    result_docs = [doc_map[did] for did in selected_doc_ids if did in doc_map]

    # Collect all chunks for selected docs
    selected_set = set(selected_doc_ids)
    all_doc_chunks = {}
    chunk_subquery_map = {}  # chunk_id → sub-query
    for (doc_id, chunk_index), chunk_data in merged_chunk_data.items():
        if doc_id in selected_set:
            if doc_id not in all_doc_chunks:
                all_doc_chunks[doc_id] = []
            all_doc_chunks[doc_id].append(chunk_data)
            chunk_subquery_map[chunk_data["chunk_id"]] = chunk_best_subquery.get(
                (doc_id, chunk_index), "")
    for doc_id in all_doc_chunks:
        all_doc_chunks[doc_id].sort(key=lambda c: c["chunk_index"])

    # Top N chunks by raw score (chunk-level candidate strategy, no doc aggregation)
    raw_sorted = sorted(merged_chunk_scores.items(), key=lambda x: -x[1])[:25]
    top_chunks_raw = []
    for key, score in raw_sorted:
        chunk_data = merged_chunk_data[key]
        chunk_data_copy = dict(chunk_data)
        chunk_data_copy["doc_id"] = key[0]
        top_chunks_raw.append(chunk_data_copy)
        # Also include chunk→subquery mapping for chunks outside selected docs
        cid = chunk_data["chunk_id"]
        if cid not in chunk_subquery_map:
            chunk_subquery_map[cid] = chunk_best_subquery.get(key, "")

    debug_info = {
        "total_chunks": len(chunks),
        "filtered_chunks": int(mask.sum()),
        "cutoff": {"method": "skipped", "kept": len(sorted_docs)},
        "decomposed_queries": per_query_debug,
        "doc_best_subquery": doc_best_subquery,
        "chunk_best_subquery": chunk_subquery_map,
        "all_doc_chunks": all_doc_chunks,
        "top_chunks_raw": top_chunks_raw,
        "top_chunks": [
            {
                "doc_id": doc_id,
                "score": round(score, 4),
                "best_chunk": merged_best_chunks.get(doc_id, {})
            }
            for doc_id, score in sorted_docs
        ]
    }

    return result_docs, debug_info
