#!/usr/bin/env python3
"""
Retrieval + Reranking Evaluation for V3 Pipeline

Evaluates two pipeline stages independently:
  1. Retrieval (embedding + BM25) — pool recall, hit rate
  2. Reranking (Haiku parallel pointwise) — final recall, MRR, recall delta

Compares two candidate strategies:
  - "doc": all chunks from top-10 docs (~20-25 chunks)
  - "chunk": top-25 chunks by raw retrieval score (no doc aggregation)

Also verifies ground truth golden sources are correct using Haiku.

Usage:
  python eval/run_retrieval_eval.py                    # full eval
  python eval/run_retrieval_eval.py --verify-only      # just verify golden sources
  python eval/run_retrieval_eval.py --skip-verify      # skip verification
  python eval/run_retrieval_eval.py --skip-rerank      # retrieval only (fast, no LLM costs)
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from v2.selector import load_documents
from v3.retriever import retrieve, retrieve_multi
from v3.llm_reranker import rerank_llm, rerank_llm_multi
from v3.decomposer import decompose_query
from query_rewriter import expand_acronyms

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RERANK_MODEL = "claude-haiku"
RETRIEVAL_TOP_K = 10
RERANK_TOP_K = 6

EVAL_DIR = Path(__file__).parent
DEV_EVAL = EVAL_DIR / "dev_eval_set.json"
TEST_EVAL = EVAL_DIR / "test_eval_set.json"
HELD_OUT_EVAL = EVAL_DIR / "held_out_eval_set.json"
CHUNKS_PATH = Path(__file__).resolve().parent.parent / "data" / "v3_chunks.json"
DOCS_PATH = Path(__file__).resolve().parent.parent / "data" / "documents_with_metadata.json"
OUTPUT_FILE = EVAL_DIR / "retrieval_eval_results.json"
HELD_OUT_OUTPUT = EVAL_DIR / "held_out_retrieval_eval_results.json"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_eval_queries(held_out: bool = False):
    """Load all in-scope queries with golden sources from eval sets."""
    queries = []
    if held_out:
        eval_sets = [(HELD_OUT_EVAL, "held_out")]
    else:
        eval_sets = [(DEV_EVAL, "dev"), (TEST_EVAL, "test")]
    for eval_path, prefix in eval_sets:
        if not eval_path.exists():
            print(f"  Warning: {eval_path} not found, skipping")
            continue
        with open(eval_path) as f:
            data = json.load(f)
        for item in data:
            sources = item.get("sources", [])
            golden_doc_ids = [s["doc_id"] for s in sources]
            if not golden_doc_ids:
                continue  # skip queries without golden sources
            queries.append({
                "id": f"{prefix}_Q{item['id']}",
                "query": item["query"],
                "golden_docs": golden_doc_ids,
                "category": item.get("category", []),
                "difficulty": item.get("difficulty", ""),
                "expected_status": item.get("expected_status", ""),
            })
    return queries


def load_chunks():
    """Load chunk data for ground truth verification."""
    with open(CHUNKS_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Ground truth verification
# ---------------------------------------------------------------------------
def verify_golden_sources(queries, documents, chunks):
    """Verify each golden source doc exists, has chunks, and is relevant.

    Returns:
        (verification_results, issues): lists of dicts
    """
    doc_map = {d["doc_id"]: d for d in documents}
    chunk_by_doc = {}
    for c in chunks:
        did = c["doc_id"]
        if did not in chunk_by_doc:
            chunk_by_doc[did] = []
        chunk_by_doc[did].append(c)

    issues = []
    verification_results = []

    # Phase 1: programmatic checks
    pairs_to_verify = []
    for q in queries:
        for golden_id in q["golden_docs"]:
            result = {
                "query_id": q["id"],
                "query": q["query"],
                "golden_doc_id": golden_id,
            }

            if golden_id not in doc_map:
                result["status"] = "MISSING_DOC"
                result["issue"] = f"Doc {golden_id} not in corpus"
                issues.append(result)
                verification_results.append(result)
                continue

            doc = doc_map[golden_id]
            result["doc_title"] = doc.get("title", "")

            doc_chunks = chunk_by_doc.get(golden_id, [])
            if not doc_chunks:
                result["status"] = "NO_CHUNKS"
                result["issue"] = f"Doc {golden_id} has no chunks in v3_chunks.json"
                issues.append(result)
                verification_results.append(result)
                continue

            result["num_chunks"] = len(doc_chunks)
            result["status"] = "OK"
            verification_results.append(result)
            pairs_to_verify.append((result, doc_chunks))

    # Phase 2: LLM relevance verification
    print(f"  Verifying {len(pairs_to_verify)} (query, doc) pairs with Haiku...")

    def verify_one(pair):
        """Ask Haiku if doc is relevant to query."""
        import anthropic
        r, doc_chunks = pair
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

        # Combine chunk texts for the doc (first 500 chars each, up to 3 chunks)
        doc_text = "\n\n".join(c["text"][:500] for c in doc_chunks[:3])

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            temperature=0,
            messages=[{
                "role": "user",
                "content": f"""Does this document contain information that helps answer the query below?

Query: {r["query"]}

Document title: {r["doc_title"]}
Document content (excerpt):
{doc_text}

Reply with ONLY valid JSON:
{{"relevant": true, "reason": "brief explanation"}}
or
{{"relevant": false, "reason": "brief explanation"}}"""
            }]
        )

        text = response.content[0].text.strip()
        if text.startswith("```"):
            text = re.sub(r'^```(?:json)?\s*\n?', '', text)
            text = re.sub(r'\n?```\s*$', '', text)
        return json.loads(text)

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(verify_one, pair): pair for pair in pairs_to_verify}
        for future in as_completed(futures):
            pair = futures[future]
            r = pair[0]
            try:
                result = future.result()
                r["relevant"] = result.get("relevant", True)
                r["relevance_reason"] = result.get("reason", "")
                if not r["relevant"]:
                    r["status"] = "NOT_RELEVANT"
                    issues.append(r)
            except Exception as e:
                r["relevant"] = "error"
                r["relevance_reason"] = str(e)

    return verification_results, issues


# ---------------------------------------------------------------------------
# Retrieval + Reranking evaluation
# ---------------------------------------------------------------------------
def evaluate_query(query_info, documents, skip_rerank=False):
    """Evaluate retrieval + reranking for a single query.

    Returns dict with per-strategy metrics.
    """
    query = query_info["query"]
    golden_docs = set(query_info["golden_docs"])

    # Expand acronyms
    effective_query = expand_acronyms(query)

    # Decompose query (needed for multi-hop retrieval)
    decomp = decompose_query(effective_query, model="ministral-14b")
    sub_queries = decomp.get("sub_queries", [effective_query])
    is_decomposed = decomp.get("needs_decomposition", False)

    # Run retrieval
    if len(sub_queries) > 1 and is_decomposed:
        candidate_docs, debug = retrieve_multi(
            sub_queries, documents, categories=None, top_k=RETRIEVAL_TOP_K
        )
    else:
        candidate_docs, debug = retrieve(
            effective_query, documents, categories=None,
            top_k=RETRIEVAL_TOP_K, skip_cutoff=True
        )

    results = {
        "query_id": query_info["id"],
        "query": query,
        "effective_query": effective_query,
        "golden_docs": list(golden_docs),
        "sub_queries": sub_queries,
        "is_decomposed": is_decomposed,
    }

    full_doc_map = {d["doc_id"]: d for d in documents}

    for strategy in ["doc", "chunk"]:
        # Build chunk candidates for this strategy
        chunk_docs = []
        retrieval_scores = {}

        if strategy == "chunk":
            for chunk in debug.get("top_chunks_raw", []):
                doc_id = chunk["doc_id"]
                full_doc = full_doc_map.get(doc_id)
                if not full_doc:
                    continue
                header = chunk.get("contextual_header", "")
                text = chunk.get("text", "")
                chunk_id = chunk.get("chunk_id", doc_id)
                if text:
                    chunk_docs.append({
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "title": full_doc["title"],
                        "text": f"{header}\n\n{text}" if header else text,
                    })
                    retrieval_scores[chunk_id] = chunk.get("score", 0)
        else:
            all_doc_chunks = debug.get("all_doc_chunks", {})
            for doc_id, chunks_list in all_doc_chunks.items():
                full_doc = full_doc_map.get(doc_id)
                if not full_doc:
                    continue
                for chunk in chunks_list:
                    header = chunk.get("contextual_header", "")
                    text = chunk.get("text", "")
                    chunk_id = chunk.get("chunk_id", doc_id)
                    if text:
                        chunk_docs.append({
                            "doc_id": doc_id,
                            "chunk_id": chunk_id,
                            "title": full_doc["title"],
                            "text": f"{header}\n\n{text}" if header else text,
                        })
                        retrieval_scores[chunk_id] = chunk.get("score", 0)

        # Pool metrics
        pool_doc_ids = set(cd["doc_id"] for cd in chunk_docs)
        pool_found = golden_docs & pool_doc_ids
        pool_missing = golden_docs - pool_doc_ids
        pool_recall = len(pool_found) / len(golden_docs) if golden_docs else 0

        strat_result = {
            "num_chunks": len(chunk_docs),
            "num_unique_docs": len(pool_doc_ids),
            "pool_recall": pool_recall,
            "pool_found": sorted(pool_found),
            "pool_missing": sorted(pool_missing),
        }

        if skip_rerank:
            strat_result.update({
                "final_recall": None,
                "final_found": [],
                "final_missing": [],
                "recall_delta": None,
                "mrr": None,
                "rerank_details": [],
            })
        else:
            # Run reranking
            chunk_subquery_map = debug.get("chunk_best_subquery", {})
            doc_subquery_map = debug.get("doc_best_subquery", {})
            effective_map = chunk_subquery_map if chunk_subquery_map else doc_subquery_map

            if is_decomposed and len(sub_queries) > 1:
                reranked, rerank_details = rerank_llm_multi(
                    effective_query, sub_queries, chunk_docs,
                    effective_map, retrieval_scores,
                    top_k=RERANK_TOP_K, model=RERANK_MODEL
                )
            else:
                reranked, rerank_details = rerank_llm(
                    effective_query, chunk_docs, retrieval_scores,
                    top_k=RERANK_TOP_K, model=RERANK_MODEL
                )

            # Final metrics
            final_chunks = [doc for doc, _ in reranked]
            final_doc_ids = set(cd["doc_id"] for cd in final_chunks)
            final_found = golden_docs & final_doc_ids
            final_missing = golden_docs - final_doc_ids
            final_recall = len(final_found) / len(golden_docs) if golden_docs else 0

            # MRR: reciprocal rank of first golden doc chunk
            mrr = 0.0
            for rank, (doc, _) in enumerate(reranked):
                if doc["doc_id"] in golden_docs:
                    mrr = 1.0 / (rank + 1)
                    break

            recall_delta = final_recall - pool_recall

            # Score analysis: golden vs non-golden
            golden_scores = [d["score"] for d in rerank_details
                             if d["doc_id"] in golden_docs]
            non_golden_scores = [d["score"] for d in rerank_details
                                 if d["doc_id"] not in golden_docs]

            strat_result.update({
                "final_recall": final_recall,
                "final_found": sorted(final_found),
                "final_missing": sorted(final_missing),
                "recall_delta": recall_delta,
                "mrr": mrr,
                "rerank_details": rerank_details,
                "golden_rerank_scores": golden_scores,
                "non_golden_avg_score": (
                    round(sum(non_golden_scores) / len(non_golden_scores), 2)
                    if non_golden_scores else 0
                ),
            })

        results[strategy] = strat_result

    return results


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def print_summary(all_results, skip_rerank=False):
    """Print aggregate metrics."""
    for strategy in ["doc", "chunk"]:
        pool_recalls = []
        final_recalls = []
        mrrs = []
        deltas = []
        pool_hits = 0
        final_hits = 0
        total = len(all_results)

        for r in all_results:
            s = r[strategy]
            pool_recalls.append(s["pool_recall"])
            if s["pool_recall"] == 1.0:
                pool_hits += 1

            if not skip_rerank:
                final_recalls.append(s["final_recall"])
                mrrs.append(s["mrr"])
                deltas.append(s["recall_delta"])
                if s["final_recall"] == 1.0:
                    final_hits += 1

        avg_pool = sum(pool_recalls) / total if total else 0
        avg_chunks = sum(r[strategy]["num_chunks"] for r in all_results) / total

        print(f"\n{'='*60}")
        print(f"Strategy: {strategy.upper()}")
        print(f"{'='*60}")
        print(f"  Queries:               {total}")
        print(f"  Avg chunks to reranker:{avg_chunks:>6.1f}")
        print(f"  Pool Recall:           {avg_pool:>6.1%}  (all-golden hit rate: {pool_hits}/{total})")

        if not skip_rerank:
            avg_final = sum(final_recalls) / total if total else 0
            avg_mrr = sum(mrrs) / total if total else 0
            avg_delta = sum(deltas) / total if total else 0
            regressions = sum(1 for d in deltas if d < 0)

            print(f"  Final Recall (@{RERANK_TOP_K}):     {avg_final:>6.1%}  (all-golden hit rate: {final_hits}/{total})")
            print(f"  Recall Delta:          {avg_delta:>+6.1%}  ({regressions} regressions)")
            print(f"  MRR:                   {avg_mrr:>6.3f}")

    # Per-query breakdown
    print(f"\n{'='*60}")
    print("PER-QUERY BREAKDOWN")
    print(f"{'='*60}")

    if skip_rerank:
        print(f"\n{'QID':<12s} {'#Gold':>5s} {'Doc Pool':>9s} {'Chk Pool':>9s} {'Notes'}")
        print("-" * 55)
        for r in all_results:
            qid = r["query_id"]
            ng = len(r["golden_docs"])
            dp = r["doc"]["pool_recall"]
            cp = r["chunk"]["pool_recall"]
            notes = []
            if cp > dp:
                notes.append("chunk_wins")
            elif dp > cp:
                notes.append("doc_wins")
            if dp < 1.0:
                notes.append(f"doc_miss:{','.join(r['doc']['pool_missing'])}")
            if cp < 1.0 and cp != dp:
                notes.append(f"chk_miss:{','.join(r['chunk']['pool_missing'])}")
            print(f"{qid:<12s} {ng:>5d} {dp:>8.0%} {cp:>8.0%}   {' '.join(notes)}")
    else:
        print(f"\n{'QID':<12s} {'#Gold':>5s} {'Doc Pool':>9s} {'Doc Final':>10s} {'Chk Pool':>9s} {'Chk Final':>10s} {'Notes'}")
        print("-" * 80)
        for r in all_results:
            qid = r["query_id"]
            ng = len(r["golden_docs"])
            dp = r["doc"]["pool_recall"]
            df = r["doc"]["final_recall"]
            cp = r["chunk"]["pool_recall"]
            cf = r["chunk"]["final_recall"]

            notes = []
            if r["doc"]["recall_delta"] < 0:
                notes.append("doc:DROPPED")
            if r["chunk"]["recall_delta"] < 0:
                notes.append("chk:DROPPED")
            if cf > df:
                notes.append("chunk_better")
            elif df > cf:
                notes.append("doc_better")
            if dp < 1.0:
                notes.append(f"miss:{','.join(r['doc']['pool_missing'])}")

            print(f"{qid:<12s} {ng:>5d} {dp:>8.0%} {df:>10.0%} {cp:>8.0%} {cf:>10.0%}   {' '.join(notes)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Retrieval + Reranking evaluation")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only verify golden sources, skip eval")
    parser.add_argument("--skip-verify", action="store_true",
                        help="Skip golden source verification")
    parser.add_argument("--skip-rerank", action="store_true",
                        help="Skip reranking (retrieval-only, no LLM costs for reranking)")
    parser.add_argument("--held-out", action="store_true",
                        help="Evaluate held-out eval set instead of dev+test")
    parser.add_argument("--eval-set", type=str, default=None,
                        help="Path to custom eval set JSON (overrides --held-out)")
    parser.add_argument("--docs", type=str, default=None,
                        help="Path to documents JSON (default: documents_with_metadata.json)")
    parser.add_argument("--output", type=str, default=None,
                        help="Custom output path for results")
    args = parser.parse_args()

    # Load data
    docs_path = args.docs or str(DOCS_PATH)
    documents = load_documents(docs_path)
    print(f"Loaded {len(documents)} documents from {docs_path}")

    if args.eval_set:
        # Load custom eval set
        queries = []
        with open(args.eval_set) as f:
            data = json.load(f)
        for item in data:
            sources = item.get("sources", [])
            golden_doc_ids = [s["doc_id"] for s in sources]
            if not golden_doc_ids:
                continue
            queries.append({
                "id": f"exp_Q{item['id']}",
                "query": item["query"],
                "golden_docs": golden_doc_ids,
                "category": item.get("category", []),
                "difficulty": item.get("difficulty", ""),
                "expected_status": item.get("expected_status", ""),
            })
    else:
        queries = load_eval_queries(held_out=args.held_out)
    print(f"Loaded {len(queries)} in-scope queries with golden sources")

    # --------------- Ground truth verification ---------------
    if not args.skip_verify:
        chunks = load_chunks()
        print(f"Loaded {len(chunks)} chunks")

        print("\nVerifying golden sources...")
        ver_results, ver_issues = verify_golden_sources(queries, documents, chunks)

        print(f"\n{'='*60}")
        print("GOLDEN SOURCE VERIFICATION")
        print(f"{'='*60}")

        ok_count = sum(1 for r in ver_results if r["status"] == "OK")
        print(f"  Total (query, doc) pairs: {len(ver_results)}")
        print(f"  OK (exists + relevant):   {ok_count}")
        print(f"  Issues:                   {len(ver_issues)}")

        if ver_issues:
            print("\n  ISSUES:")
            for issue in ver_issues:
                status = issue["status"]
                qid = issue["query_id"]
                did = issue.get("golden_doc_id", "?")
                title = issue.get("doc_title", "")
                print(f"    [{status}] {qid} -> {did} ({title})")
                if "issue" in issue:
                    print(f"           {issue['issue']}")
                if "relevance_reason" in issue:
                    print(f"           {issue['relevance_reason']}")
        else:
            print("\n  All golden sources verified OK.")

        # Show verification details
        print(f"\n  Details:")
        for r in ver_results:
            marker = "OK" if r["status"] == "OK" else r["status"]
            reason = r.get("relevance_reason", "")
            reason_short = reason[:60] + "..." if len(reason) > 60 else reason
            print(f"    {r['query_id']:<12s} {r['golden_doc_id']:<10s} [{marker}] {reason_short}")

        if args.verify_only:
            return

    # --------------- Retrieval + Reranking eval ---------------
    mode = "retrieval only" if args.skip_rerank else "retrieval + reranking"
    print(f"\nRunning {mode} eval on {len(queries)} queries...")
    if not args.skip_rerank:
        print(f"Rerank model: {RERANK_MODEL}")

    all_results = []
    for i, q in enumerate(queries):
        qid = q["id"]
        print(f"  [{i+1}/{len(queries)}] {qid}: {q['query'][:50]}...", end="", flush=True)
        t0 = time.time()

        result = evaluate_query(q, documents, skip_rerank=args.skip_rerank)
        elapsed = time.time() - t0

        dp = result["doc"]["pool_recall"]
        cp = result["chunk"]["pool_recall"]

        if args.skip_rerank:
            print(f"  pool: doc={dp:.0%} chunk={cp:.0%}  [{elapsed:.1f}s]")
        else:
            df = result["doc"]["final_recall"]
            cf = result["chunk"]["final_recall"]
            print(f"  doc:{dp:.0%}->{df:.0%}  chunk:{cp:.0%}->{cf:.0%}  [{elapsed:.1f}s]")

        all_results.append(result)

    # Summary
    print_summary(all_results, skip_rerank=args.skip_rerank)

    # Save
    output_path = args.output or (HELD_OUT_OUTPUT if args.held_out else OUTPUT_FILE)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
