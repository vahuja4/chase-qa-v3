"""
Debug which expected docs are missing from the retrieval pool and why.

For each multi-hop eval query:
1. Run decomposition + retrieval (same as pipeline)
2. Compare candidate pool to expected docs
3. For missing docs: show their raw embedding + BM25 scores and rank
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from v2.selector import load_documents
from v2.scope import check_scope_and_categories
from v3.decomposer import decompose_query
from v3.retriever import _load_chunks, _get_bm25, _tokenize
from v3.embeddings import load_embeddings, encode_query, cosine_similarity
import numpy as np

V3_MODEL = "ministral-14b"

# Load everything once
documents = load_documents()
chunks = _load_chunks()
emb_data = load_embeddings()
embeddings_matrix = emb_data["embeddings"]
chunk_doc_ids = emb_data["doc_ids"]
bm25 = _get_bm25(chunks)

with open("eval/multihop_eval_set.json") as f:
    eval_set = json.load(f)

doc_titles = {d["doc_id"]: d["title"] for d in documents}

def get_doc_scores(query, categories):
    """Get per-doc scores for a single query, returning ALL docs ranked."""
    category_set = set(categories) if categories else None
    mask = np.array([
        chunk["category"] in category_set if category_set else True
        for chunk in chunks
    ])

    query_vec = encode_query(query)
    emb_scores = cosine_similarity(query_vec, embeddings_matrix)
    bm25_scores = bm25.get_scores(_tokenize(query))

    # Normalize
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

    combined = 0.8 * norm_emb + 0.2 * norm_bm25

    # Aggregate chunks to docs
    doc_scores = {}
    for idx in range(len(chunks)):
        if not mask[idx]:
            continue
        doc_id = chunk_doc_ids[idx]
        score = float(combined[idx])
        raw_emb = float(emb_scores[idx])
        raw_bm25 = float(bm25_scores[idx])
        if doc_id not in doc_scores or score > doc_scores[doc_id][0]:
            doc_scores[doc_id] = (score, raw_emb, raw_bm25)

    ranked = sorted(doc_scores.items(), key=lambda x: x[1][0], reverse=True)
    return ranked


def check_category_filter(doc_id, categories):
    """Check if a doc's chunks are in the category filter."""
    doc_chunks = [c for c in chunks if c["doc_id"] == doc_id]
    if not doc_chunks:
        return "NO_CHUNKS"
    cat = doc_chunks[0]["category"]
    if categories and cat not in categories:
        return f"FILTERED (doc cat={cat}, query cats={categories})"
    return "PASS"


print("=" * 80)
print("POOL GAP ANALYSIS: Why expected docs don't make it to the candidate pool")
print("=" * 80)

total_expected = 0
total_missing = 0
missing_reasons = {"category_filter": 0, "low_rank": 0, "no_chunks": 0}

for q in eval_set:
    qid = q["id"]
    query = q["query"]
    expected_ids = {s["doc_id"] for s in q["sources"]}
    total_expected += len(expected_ids)

    # Get categories (same as pipeline)
    scope = check_scope_and_categories(query, model=V3_MODEL)
    categories = scope["categories"]

    # Decompose
    decomp = decompose_query(query, model=V3_MODEL)
    sub_queries = decomp["sub_queries"]

    # For each sub-query, get scores for ALL docs
    best_rank_per_doc = {}  # doc_id → best rank across sub-queries
    best_score_per_doc = {}
    best_sq_per_doc = {}

    for sq in sub_queries:
        ranked = get_doc_scores(sq, categories)
        for rank, (doc_id, (score, raw_emb, raw_bm25)) in enumerate(ranked):
            if doc_id not in best_rank_per_doc or rank < best_rank_per_doc[doc_id]:
                best_rank_per_doc[doc_id] = rank
                best_score_per_doc[doc_id] = (score, raw_emb, raw_bm25)
                best_sq_per_doc[doc_id] = sq

    # Check which expected docs are in the top 10 (pipeline uses top_k=10)
    top10_ids = set(list(best_rank_per_doc.keys())[:10])
    # Actually need to re-sort by best score to get the real top 10
    all_by_score = sorted(best_score_per_doc.items(), key=lambda x: x[1][0], reverse=True)
    top10_ids = {doc_id for doc_id, _ in all_by_score[:10]}

    missing = expected_ids - top10_ids
    if missing:
        total_missing += len(missing)
        print(f"\nQ{qid:02d}: {query[:70]}")
        print(f"  Categories: {categories}")
        print(f"  Sub-queries: {sub_queries}")
        print(f"  Expected: {sorted(expected_ids)}  Pool: {len(expected_ids & top10_ids)}/{len(expected_ids)}")
        print(f"  MISSING from pool:")
        for doc_id in sorted(missing):
            cat_status = check_category_filter(doc_id, categories)
            if cat_status != "PASS":
                missing_reasons["category_filter"] += 1
                print(f"    {doc_id} ({doc_titles.get(doc_id, '?')[:50]})")
                print(f"      → {cat_status}")
            elif doc_id in best_rank_per_doc:
                rank = best_rank_per_doc[doc_id]
                score, raw_emb, raw_bm25 = best_score_per_doc[doc_id]
                sq = best_sq_per_doc[doc_id]
                missing_reasons["low_rank"] += 1
                print(f"    {doc_id} ({doc_titles.get(doc_id, '?')[:50]})")
                print(f"      → RANK {rank+1} (need top 10), combined={score:.4f}, emb={raw_emb:.4f}, bm25={raw_bm25:.2f}")
                print(f"      → Best sub-query: '{sq[:60]}'")
                # Show what's ranked above it
                docs_above = [(did, s) for did, s in all_by_score[:rank] if did not in expected_ids]
                if docs_above:
                    print(f"      → Non-expected docs ranked above: {[did for did, _ in docs_above[:3]]}")
            else:
                missing_reasons["no_chunks"] += 1
                print(f"    {doc_id} ({doc_titles.get(doc_id, '?')[:50]})")
                print(f"      → NO CHUNKS/EMBEDDINGS FOUND")

print(f"\n{'='*80}")
print(f"SUMMARY")
print(f"{'='*80}")
print(f"Total expected docs: {total_expected}")
print(f"Total missing from pool: {total_missing}")
print(f"  Category filter: {missing_reasons['category_filter']}")
print(f"  Low rank (>10): {missing_reasons['low_rank']}")
print(f"  No chunks:      {missing_reasons['no_chunks']}")
