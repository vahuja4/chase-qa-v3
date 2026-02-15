"""
Compare reranker models on multi-hop eval set.

Runs retrieval once, then reranks with each model to compare
which expected docs survive each reranker's scoring.

Usage: python eval/compare_rerankers.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from v2.selector import load_documents
from v3.retriever import retrieve_multi
from v3.decomposer import decompose_query
from v2.scope import check_scope_and_categories

# Load eval set
with open("eval/multihop_eval_set.json") as f:
    eval_set = json.load(f)

documents = load_documents()

V3_MODEL = "ministral-14b"


def run_retrieval(query, categories):
    """Run decomposition + retrieval (shared across all rerankers)."""
    decomp = decompose_query(query, model=V3_MODEL)
    sub_queries = decomp["sub_queries"]
    candidate_docs, debug = retrieve_multi(
        sub_queries, documents, categories=categories, top_k=10
    )
    return candidate_docs, debug, decomp


def build_chunk_docs(candidate_docs, debug):
    """Build chunk docs for reranking (same as pipeline.py)."""
    chunk_docs = []
    chunk_map = {}
    for tc in debug["top_chunks"][:len(candidate_docs)]:
        best = tc.get("best_chunk", {})
        header = best.get("contextual_header", "")
        chunk_text = best.get("text", "")
        doc_id = tc["doc_id"]
        full_doc = next((d for d in candidate_docs if d["doc_id"] == doc_id), None)
        if full_doc and chunk_text:
            cd = {
                "doc_id": doc_id,
                "title": full_doc["title"],
                "text": f"{header}\n\n{chunk_text}" if header else chunk_text,
            }
            chunk_docs.append(cd)
            chunk_map[doc_id] = cd
    if not chunk_docs:
        chunk_docs = candidate_docs
        chunk_map = {d["doc_id"]: d for d in candidate_docs}
    return chunk_docs, chunk_map


def rerank_with_current(query, chunk_docs, sub_queries, doc_subquery_map, is_decomposed):
    """Rerank with current ms-marco-MiniLM-L6-v2."""
    from v3.reranker import rerank, rerank_multi
    if is_decomposed and doc_subquery_map:
        return rerank_multi(sub_queries, chunk_docs, doc_subquery_map, top_k=6)
    else:
        return rerank(query, chunk_docs, top_k=6)


def rerank_with_model(model_name, query, chunk_docs, sub_queries, doc_subquery_map, is_decomposed, max_chars=None):
    """Rerank with a specific cross-encoder model."""
    from sentence_transformers import CrossEncoder
    model = _get_model(model_name)
    max_c = max_chars or 1500

    if is_decomposed and doc_subquery_map:
        # Per-sub-query reranking
        subquery_docs = {}
        for doc in chunk_docs:
            sq = doc_subquery_map.get(doc["doc_id"], sub_queries[0])
            subquery_docs.setdefault(sq, []).append(doc)

        doc_scores = {}
        doc_refs = {}
        for sq, docs in subquery_docs.items():
            pairs = [(sq, doc["text"][:max_c]) for doc in docs]
            scores = model.predict(pairs)
            for doc, score in zip(docs, scores):
                doc_id = doc["doc_id"]
                doc_refs[doc_id] = doc
                if doc_id not in doc_scores or float(score) > doc_scores[doc_id]:
                    doc_scores[doc_id] = float(score)
    else:
        pairs = [(query, doc["text"][:max_c]) for doc in chunk_docs]
        scores = model.predict(pairs)
        doc_scores = {doc["doc_id"]: float(s) for doc, s in zip(chunk_docs, scores)}
        doc_refs = {doc["doc_id"]: doc for doc in chunk_docs}

    sorted_ids = sorted(doc_scores, key=doc_scores.get, reverse=True)[:6]
    return [(doc_refs[did], doc_scores[did]) for did in sorted_ids]


_model_cache = {}
def _get_model(model_name):
    if model_name not in _model_cache:
        from sentence_transformers import CrossEncoder
        kwargs = {}
        if "jina" in model_name:
            kwargs["trust_remote_code"] = True
        _model_cache[model_name] = CrossEncoder(model_name, **kwargs)
    return _model_cache[model_name]


def apply_floor(reranked, floor):
    """Apply score floor, keep at least top doc."""
    kept = [(doc["doc_id"], float(score)) for doc, score in reranked if score >= floor]
    if not kept:
        kept = [(reranked[0][0]["doc_id"], float(reranked[0][1]))]
    return {doc_id for doc_id, _ in kept}


MODELS = {
    "MiniLM-L6 (current)": {
        "name": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "max_chars": 1500,
        # MiniLM outputs raw logits (-10 to +10)
        "floor_single": -2.0,
        "floor_decomp": -4.0,
    },
    "IBM-Granite": {
        "name": "ibm-granite/granite-embedding-reranker-english-r2",
        "max_chars": 8000,  # 8K token context — let it see full chunks
        # Granite outputs sigmoid scores (0-1), need different floors
        "floor_single": 0.1,
        "floor_decomp": 0.05,
    },
}


def main():
    # Step 1: Run retrieval for all queries (shared)
    print("=== Phase 1: Retrieval (shared) ===\n")
    query_data = []
    for q in eval_set:
        query = q["query"]
        scope = check_scope_and_categories(query, model=V3_MODEL)
        categories = scope["categories"]

        candidate_docs, debug, decomp = run_retrieval(query, categories)
        chunk_docs, chunk_map = build_chunk_docs(candidate_docs, debug)
        doc_subquery_map = debug.get("doc_best_subquery", {})

        expected_ids = {s["doc_id"] for s in q["sources"]}
        pool_ids = {d["doc_id"] for d in candidate_docs}
        pool_found = len(expected_ids & pool_ids)

        query_data.append({
            "id": q["id"],
            "query": query,
            "expected_ids": expected_ids,
            "pool_ids": pool_ids,
            "pool_found": pool_found,
            "chunk_docs": chunk_docs,
            "chunk_map": chunk_map,
            "sub_queries": decomp["sub_queries"],
            "is_decomposed": decomp["needs_decomposition"],
            "doc_subquery_map": doc_subquery_map,
        })
        print(f"  Q{q['id']:02d} pool={pool_found}/{len(expected_ids)}  subs={decomp['sub_queries'][:2]}")

    # Step 2: Rerank with each model
    print(f"\n=== Phase 2: Reranking Comparison ===\n")

    # Pre-load models
    print("Loading models...")
    for label, cfg in MODELS.items():
        if label != "MiniLM-L6 (current)":
            t0 = time.time()
            _get_model(cfg["name"])
            print(f"  {label}: {time.time()-t0:.1f}s")

    results = {label: {"total_expected": 0, "pool_found": 0, "final_found": 0, "per_query": []} for label in MODELS}

    for qd in query_data:
        qid = qd["id"]
        expected = qd["expected_ids"]
        is_decomp = qd["is_decomposed"]

        for label, cfg in MODELS.items():
            results[label]["total_expected"] += len(expected)
            results[label]["pool_found"] += qd["pool_found"]

            t0 = time.time()
            if label == "MiniLM-L6 (current)":
                reranked = rerank_with_current(
                    qd["query"], qd["chunk_docs"],
                    qd["sub_queries"], qd["doc_subquery_map"], is_decomp
                )
            else:
                reranked = rerank_with_model(
                    cfg["name"], qd["query"], qd["chunk_docs"],
                    qd["sub_queries"], qd["doc_subquery_map"], is_decomp,
                    max_chars=cfg["max_chars"]
                )
            rerank_ms = round((time.time() - t0) * 1000)

            floor = cfg["floor_decomp"] if is_decomp else cfg["floor_single"]
            final_ids = apply_floor(reranked, floor)
            final_found = len(expected & final_ids)
            results[label]["final_found"] += final_found

            scores = {doc["doc_id"]: round(float(s), 2) for doc, s in reranked}
            results[label]["per_query"].append({
                "id": qid,
                "final_found": final_found,
                "expected": len(expected),
                "scores": scores,
                "rerank_ms": rerank_ms,
            })

        # Print per-query comparison
        line = f"Q{qid:02d} "
        for label in MODELS:
            pq = results[label]["per_query"][-1]
            line += f"  {label}: {pq['final_found']}/{pq['expected']} ({pq['rerank_ms']}ms)"
        print(line)

    # Summary
    print(f"\n{'='*70}")
    print(f"{'Model':<25} {'Pool Recall':>12} {'Final Recall':>14} {'Improvement':>12}")
    print(f"{'='*70}")
    for label in MODELS:
        r = results[label]
        total = r["total_expected"]
        pool = r["pool_found"]
        final = r["final_found"]
        print(f"{label:<25} {pool}/{total} ({round(100*pool/total)}%){'':<3} {final}/{total} ({round(100*final/total)}%){'':<5} {'baseline' if label == 'MiniLM-L6 (current)' else f'+{final - results[list(MODELS.keys())[0]]['final_found']} docs'}")

    # Show per-query detail for cases where models differ
    print(f"\n{'='*70}")
    print("QUERIES WHERE MODELS DIFFER:")
    for i, qd in enumerate(query_data):
        qid = qd["id"]
        finals = {label: results[label]["per_query"][i]["final_found"] for label in MODELS}
        if len(set(finals.values())) > 1:
            print(f"\n  Q{qid:02d}: {qd['query'][:60]}")
            print(f"    Expected: {sorted(qd['expected_ids'])}")
            for label in MODELS:
                pq = results[label]["per_query"][i]
                print(f"    {label}: {pq['final_found']}/{pq['expected']}  scores={pq['scores']}")


if __name__ == "__main__":
    main()
