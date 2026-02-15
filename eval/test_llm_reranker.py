"""
Test LLM reranker on multi-hop eval set.

Compares:
1. Granite cross-encoder (current)
2. LLM reranker - Ministral 14B
3. LLM reranker - Claude Haiku

Usage:
    python eval/test_llm_reranker.py              # all 3
    python eval/test_llm_reranker.py haiku         # haiku only (+ granite baseline)
    python eval/test_llm_reranker.py ministral     # ministral only (+ granite baseline)
"""
import json
import sys
import time

sys.path.insert(0, "src")

from v2.selector import load_documents
from v2.scope import check_scope_and_categories
from v3.decomposer import decompose_query
from v3.retriever import retrieve_multi
from v3.reranker import rerank, rerank_multi
from v3.llm_reranker import rerank_llm, rerank_llm_multi

V3_MODEL = "ministral-14b"

# Which LLM rerankers to test
arg = sys.argv[1] if len(sys.argv) > 1 else "all"
LLM_MODELS = {
    "all": [("ministral-14b", "Ministral"), ("claude-haiku", "Haiku")],
    "haiku": [("claude-haiku", "Haiku")],
    "ministral": [("ministral-14b", "Ministral")],
}
models_to_test = LLM_MODELS.get(arg, LLM_MODELS["all"])

documents = load_documents()
with open("eval/multihop_eval_set.json") as f:
    eval_set = json.load(f)

total_expected = 0
granite_hits = 0
llm_hits = {name: 0 for _, name in models_to_test}

for q in eval_set:
    qid = q["id"]
    query = q["query"]
    expected_ids = {s["doc_id"] for s in q["sources"]}
    total_expected += len(expected_ids)

    # Scope + decompose
    scope = check_scope_and_categories(query, model=V3_MODEL)
    decomp = decompose_query(query, model=V3_MODEL)
    sub_queries = decomp["sub_queries"]
    is_decomposed = decomp["needs_decomposition"]

    # Retrieval (no category filter)
    candidate_docs, retrieval_debug = retrieve_multi(
        sub_queries, documents, categories=None, top_k=10
    )

    pool_ids = {d["doc_id"] for d in candidate_docs}

    # Build chunk docs + retrieval scores for reranking
    chunk_docs = []
    retrieval_scores = {}
    for tc in retrieval_debug["top_chunks"][:len(candidate_docs)]:
        best = tc.get("best_chunk", {})
        header = best.get("contextual_header", "")
        chunk_text = best.get("text", "")
        doc_id = tc["doc_id"]
        full_doc = next((d for d in candidate_docs if d["doc_id"] == doc_id), None)
        if full_doc and chunk_text:
            chunk_docs.append({
                "doc_id": doc_id,
                "title": full_doc["title"],
                "text": f"{header}\n\n{chunk_text}" if header else chunk_text,
            })
            retrieval_scores[doc_id] = tc["score"]

    doc_subquery_map = retrieval_debug.get("doc_best_subquery", {})

    # --- Granite cross-encoder ---
    t0 = time.time()
    if is_decomposed and doc_subquery_map:
        granite_reranked = rerank_multi(sub_queries, chunk_docs, doc_subquery_map, top_k=6)
    else:
        granite_reranked = rerank(query, chunk_docs, top_k=6)
    granite_ms = round((time.time() - t0) * 1000)
    granite_ids = {doc["doc_id"] for doc, _ in granite_reranked}
    granite_q_hits = len(expected_ids & granite_ids)
    granite_hits += granite_q_hits

    pool_hits = len(expected_ids & pool_ids)
    line = f"Q{qid:02d} pool={pool_hits}/{len(expected_ids)}  granite={granite_q_hits}/{len(expected_ids)} ({granite_ms:>5}ms)"

    # --- LLM rerankers ---
    llm_results = {}
    for model_key, model_name in models_to_test:
        t0 = time.time()
        if is_decomposed and doc_subquery_map:
            llm_reranked = rerank_llm_multi(query, sub_queries, chunk_docs,
                                            doc_subquery_map, retrieval_scores,
                                            top_k=6, model=model_key)
        else:
            llm_reranked = rerank_llm(query, chunk_docs, retrieval_scores,
                                      top_k=6, model=model_key)
        ms = round((time.time() - t0) * 1000)
        ids = {doc["doc_id"] for doc, _ in llm_reranked}
        q_hits = len(expected_ids & ids)
        llm_hits[model_name] += q_hits
        llm_results[model_name] = (ids, q_hits, ms)
        line += f"  {model_name.lower()}={q_hits}/{len(expected_ids)} ({ms:>5}ms)"

    # Find winner
    all_scores = {"Granite": granite_q_hits}
    all_scores.update({name: llm_results[name][1] for name in llm_results})
    best_score = max(all_scores.values())
    winners = [k for k, v in all_scores.items() if v == best_score]
    if len(winners) < len(all_scores):
        line += f"  ← {'+'.join(winners)}"

    print(line)

print(f"\n{'='*70}")
summary = f"TOTAL ({total_expected} expected):  Granite {granite_hits}/{total_expected} ({100*granite_hits/total_expected:.0f}%)"
for _, name in models_to_test:
    h = llm_hits[name]
    summary += f"  {name} {h}/{total_expected} ({100*h/total_expected:.0f}%)"
print(summary)
