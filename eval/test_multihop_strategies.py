"""
Test script for multi-hop strategies: decomposer few-shots + per_subquery_rerank + map_reduce.
"""

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from v2.selector import load_documents
from v3.decomposer import decompose_query
from v3 import pipeline as v3_pipeline

documents = load_documents()

# ─── Test 1: Decomposer few-shots ─────────────────────────────────────────────
print("=" * 70)
print("TEST 1: Decomposer Few-Shot Improvements")
print("=" * 70)

decomp_queries = [
    {
        "query": "going on a business trip to europe what should i know about using my card",
        "expect_decomp": True,
        "label": "business trip + card abroad"
    },
    {
        "query": "budgeting and cash management same thing or different",
        "expect_decomp": True,
        "label": "budgeting vs cash mgmt"
    },
    {
        "query": "is chase credit journey worth it if my score is only 580",
        "expect_decomp": True,
        "label": "Credit Journey + 580 score"
    },
    {
        "query": "590 credit score trying to buy a car whats my situation look like",
        "expect_decomp": False,
        "label": "590 + car (should be SINGLE topic)"
    },
    {
        "query": "i have a 580 credit score can i get a mortgage",
        "expect_decomp": True,
        "label": "580 score + mortgage"
    },
]

decomp_pass = 0
for q in decomp_queries:
    result = decompose_query(q["query"])
    actual = result["needs_decomposition"]
    status = "PASS" if actual == q["expect_decomp"] else "FAIL"
    if status == "PASS":
        decomp_pass += 1
    print(f"\n  [{status}] {q['label']}")
    print(f"    Query: {q['query']}")
    print(f"    Expected decomp: {q['expect_decomp']}, Got: {actual}")
    print(f"    Sub-queries: {result['sub_queries']}")
    print(f"    Query type: {result['query_type']}")

print(f"\n  Decomposer: {decomp_pass}/{len(decomp_queries)} passed")

# ─── Test 2: per_subquery_rerank strategy ──────────────────────────────────────
print("\n" + "=" * 70)
print("TEST 2: per_subquery_rerank Strategy (Multi-Hop Queries)")
print("=" * 70)

# Set strategy
v3_pipeline.MULTI_HOP_STRATEGY = "per_subquery_rerank"

multihop_queries = [
    {
        "query": "going on a business trip to europe what should i know about using my card",
        "label": "business trip + card abroad",
        "want_docs": ["doc_045", "doc_042"],  # business travel + international card
    },
    {
        "query": "is chase credit journey worth it if my score is only 580",
        "label": "Credit Journey + 580 score",
        "want_docs": ["doc_034", "doc_043"],  # 580 score + credit journey
    },
    {
        "query": "i have a 580 credit score can i get a mortgage",
        "label": "580 score + mortgage",
        "want_docs": ["doc_034", "doc_061"],  # 580 score + mortgage
    },
]

for q in multihop_queries:
    print(f"\n  Query: {q['query']}")
    print(f"  Label: {q['label']}")
    t0 = time.time()
    result = v3_pipeline.answer(q["query"], documents)
    elapsed = time.time() - t0
    print(f"  Status: {result['status']}  ({elapsed:.1f}s)")

    # Check which strategy step ran
    strategy_steps = [s for s in result["steps"] if "Per-Subquery" in s.get("name", "")]
    if strategy_steps:
        step = strategy_steps[0]
        print(f"  Strategy step: {step['name']} ({step['duration_ms']}ms)")
        print(f"    Merged chunks: {step['data'].get('merged_count', '?')}")
        print(f"    Selected: {step['data'].get('selected', '?')}")

    # Show final docs
    if result.get("sources"):
        doc_ids = [s["doc_id"] for s in result["sources"]]
        print(f"  Source doc_ids: {doc_ids}")
        found = [d for d in q["want_docs"] if d in doc_ids]
        missing = [d for d in q["want_docs"] if d not in doc_ids]
        print(f"    Found wanted: {found}")
        if missing:
            print(f"    MISSING: {missing}")
    else:
        print(f"  No sources returned")

    if result.get("answer"):
        print(f"  Answer (first 200 chars): {result['answer'][:200]}...")

# ─── Test 3: map_reduce strategy ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("TEST 3: map_reduce Strategy")
print("=" * 70)

v3_pipeline.MULTI_HOP_STRATEGY = "map_reduce"

q = "is chase credit journey worth it if my score is only 580"
print(f"\n  Query: {q}")
t0 = time.time()
result = v3_pipeline.answer(q, documents)
elapsed = time.time() - t0
print(f"  Status: {result['status']}  ({elapsed:.1f}s)")

# Show map + reduce steps
for step in result["steps"]:
    if step["name"] in ("Map Phase", "Reduce Phase (Synthesis)"):
        print(f"  Step: {step['name']} ({step['duration_ms']}ms, {step['status']})")
        if step["name"] == "Map Phase":
            for sp in step["data"].get("sub_pipelines", []):
                print(f"    Sub: \"{sp['sub_query']}\" → answer={'yes' if sp['has_answer'] else 'no'}, sources={sp.get('sources', [])}")

if result.get("sources"):
    print(f"  Final sources: {[s['doc_id'] for s in result['sources']]}")
if result.get("answer"):
    print(f"  Synthesized answer (first 300 chars): {result['answer'][:300]}...")

# ─── Test 4: Single-hop sanity check ──────────────────────────────────────────
print("\n" + "=" * 70)
print("TEST 4: Single-Hop Sanity (should use merged strategy)")
print("=" * 70)

v3_pipeline.MULTI_HOP_STRATEGY = "per_subquery_rerank"

single_queries = [
    "what is PMI and how do i get rid of it",
    "how much does it cost to charge an electric car",
]

for q in single_queries:
    print(f"\n  Query: {q}")
    t0 = time.time()
    result = v3_pipeline.answer(q, documents)
    elapsed = time.time() - t0
    print(f"  Status: {result['status']}  ({elapsed:.1f}s)")

    # Verify it used merged (LLM Reranking), not per-subquery
    step_names = [s["name"] for s in result["steps"]]
    if "Per-Subquery Retrieval + Reranking" in step_names:
        print(f"  WARNING: Used per_subquery strategy on single-hop query!")
    elif "LLM Reranking" in step_names:
        print(f"  OK: Used merged strategy (LLM Reranking)")
    elif "Cross-Encoder Reranking" in step_names:
        print(f"  OK: Used merged strategy (Cross-Encoder)")
    else:
        print(f"  Steps: {step_names}")

    if result.get("sources"):
        print(f"  Sources: {[s['doc_id'] for s in result['sources']]}")
    if result.get("answer"):
        print(f"  Answer (first 150 chars): {result['answer'][:150]}...")

# Reset
v3_pipeline.MULTI_HOP_STRATEGY = "per_subquery_rerank"

print("\n" + "=" * 70)
print("ALL TESTS COMPLETE")
print("=" * 70)
