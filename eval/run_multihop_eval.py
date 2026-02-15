"""
Run multi-hop evaluation set through V3 pipeline and measure source recall.

Usage: python eval/run_multihop_eval.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from v2.selector import load_documents
from v3.pipeline import answer


def main():
    documents = load_documents()
    with open("eval/multihop_eval_set.json") as f:
        eval_set = json.load(f)

    total_expected = 0
    total_found_pool = 0
    total_found_final = 0
    results = []

    for q in eval_set:
        query = q["query"]
        expected_ids = {s["doc_id"] for s in q["sources"]}
        total_expected += len(expected_ids)

        t0 = time.time()
        resp = answer(query, documents)
        elapsed = round(time.time() - t0, 1)

        # Get pool docs (from retrieval step)
        retrieval_step = next((s for s in resp["steps"] if s["name"] == "Embedding + BM25 Retrieval"), None)
        pool_ids = set()
        if retrieval_step:
            pool_ids = {d["doc_id"] for d in retrieval_step["data"].get("documents", [])}

        # Get final docs (from reranking step — supports both cross-encoder and LLM reranker)
        rerank_step = next((s for s in resp["steps"] if "Rerank" in s["name"]), None)
        final_ids = set()
        if rerank_step:
            final_ids = {d["doc_id"] for d in rerank_step["data"].get("documents", [])}

        pool_found = expected_ids & pool_ids
        final_found = expected_ids & final_ids
        total_found_pool += len(pool_found)
        total_found_final += len(final_found)

        # Decomposition info
        decomp_step = next((s for s in resp["steps"] if s["name"] == "Query Decomposition"), None)
        sub_queries = decomp_step["data"]["sub_queries"] if decomp_step else [query]

        # Rerank scores/ranks
        rerank_scores = {}
        if rerank_step:
            for entry in rerank_step["data"].get("reranked", []):
                rerank_scores[entry["doc_id"]] = entry.get("score", entry.get("rank", "?"))

        status = resp.get("status", "?")
        missing_pool = expected_ids - pool_ids
        missing_final = expected_ids - final_ids

        result = {
            "id": q["id"],
            "query": query[:60],
            "status": status,
            "pool_recall": f"{len(pool_found)}/{len(expected_ids)}",
            "final_recall": f"{len(final_found)}/{len(expected_ids)}",
            "missing_pool": sorted(missing_pool) if missing_pool else [],
            "missing_final": sorted(missing_final) if missing_final else [],
            "sub_queries": sub_queries,
            "rerank_scores": {k: v for k, v in sorted(rerank_scores.items(), key=lambda x: -x[1])},
            "time_s": elapsed,
        }
        results.append(result)

        pool_str = f"Pool {len(pool_found)}/{len(expected_ids)}"
        final_str = f"Final {len(final_found)}/{len(expected_ids)}"
        print(f"Q{q['id']:02d} [{status:20s}] {pool_str:10s} {final_str:10s} {elapsed:5.1f}s  {query[:50]}")

    print(f"\n{'='*60}")
    print(f"Pool recall:  {total_found_pool}/{total_expected} ({round(100*total_found_pool/total_expected)}%)")
    print(f"Final recall: {total_found_final}/{total_expected} ({round(100*total_found_final/total_expected)}%)")

    # Show detailed results for failures
    print(f"\n{'='*60}")
    print("DETAILED FAILURES (missing from final):")
    for r in results:
        if r["missing_final"]:
            print(f"\nQ{r['id']:02d}: {r['query']}")
            print(f"  Sub-queries: {r['sub_queries']}")
            print(f"  Missing pool: {r['missing_pool']}")
            print(f"  Missing final: {r['missing_final']}")
            print(f"  Rerank scores: {r['rerank_scores']}")


if __name__ == "__main__":
    main()
