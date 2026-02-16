#!/usr/bin/env python3
"""
4-Way Compression Comparison

Runs each query through 4 pipeline variants:
  1. V2        — full LLM-based retrieval (no embeddings, no compression)
  2. V3 none   — embedding pipeline, compression off
  3. V3 EXIT   — embedding pipeline, EXIT-style compression (original query only)
  4. V3 DGCC   — embedding pipeline, DGCC compression (per sub-query union)

Usage:
    python eval/compare_compression.py
    python eval/compare_compression.py --debug   # Show full pipeline logs
"""

import os
import sys
import time
import json
import textwrap

# Quiet mode unless debug
if "--debug" not in sys.argv:
    os.environ["LLM_QUIET"] = "1"
    os.environ["RETRIEVER_QUIET"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from v2.pipeline import Pipeline as V2Pipeline
from v2.selector import load_documents
from v3 import pipeline as v3_pipeline

# --- Queries ---
# Mix of multi-hop and single-hop from test eval set
QUERIES = [
    {
        "id": "Q16",
        "query": "bad credit and buying a car what should i do first fix my score or just go for it",
        "type": "multi-hop",
        "expected_sources": ["doc_003", "doc_031"],
    },
    {
        "id": "Q18",
        "query": "buying a house out of state in a hot market any tips",
        "type": "multi-hop",
        "expected_sources": ["doc_054", "doc_058"],
    },
    {
        "id": "Q1",
        "query": "salvage title car can i drive it on the road",
        "type": "single-hop",
        "expected_sources": ["doc_008"],
    },
    {
        "id": "Q5",
        "query": "50 30 20 budgeting rule explain",
        "type": "single-hop",
        "expected_sources": ["doc_020"],
    },
]

# --- Colors ---
class C:
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    RED = "\033[91m"
    END = "\033[0m"


def get_compression_step(result):
    """Extract compression step data from pipeline result."""
    for step in result.get("steps", []):
        if "Compression" in step.get("name", ""):
            return step
    return None


def get_sources(result):
    """Extract source doc_ids from result."""
    sources = result.get("sources", [])
    if not sources:
        return []
    ids = []
    for s in sources:
        if isinstance(s, dict):
            ids.append(s.get("doc_id", "?"))
        elif isinstance(s, str):
            ids.append(s)
    return ids


def get_gen_ms(result):
    """Extract generation step timing from result."""
    for step in result.get("steps", []):
        if "Generation" in step.get("name", ""):
            return step.get("duration_ms", 0)
    return 0


def run_v2(v2, query_text):
    """Run V2 pipeline, return normalized result."""
    result = v2.answer(query_text)
    gen_ms = result.get("debug", {}).get("timings", {}).get("generation", 0)
    # V2 timings are in seconds, convert to ms
    if isinstance(gen_ms, float) and gen_ms < 100:
        gen_ms = round(gen_ms * 1000)
    return {
        "pipeline": "V2",
        "status": result.get("status"),
        "answer": result.get("answer", ""),
        "sources": get_sources(result),
        "total_ms": result.get("total_time_ms", 0),
        "comp_ratio": None,
        "comp_method": None,
        "compression": None,
        "sub_queries": None,
        "gen_ms": gen_ms,
    }


def run_v3(documents, query_text, compress_mode):
    """Run V3 pipeline with given compression mode."""
    result = v3_pipeline.answer(
        query_text, documents, compress=compress_mode, skip_verification=True
    )

    comp_step = get_compression_step(result)
    comp_data = comp_step.get("data", {}) if comp_step else {}

    # Extract sub-queries from decomposition step
    sub_queries = None
    for step in result.get("steps", []):
        if "Decomposition" in step.get("name", ""):
            sub_queries = step.get("data", {}).get("sub_queries", [])

    label_map = {False: "V3 (none)", "exit": "V3 + EXIT", "dgcc": "V3 + DGCC"}

    return {
        "pipeline": label_map.get(compress_mode, f"V3 ({compress_mode})"),
        "status": result.get("status"),
        "answer": result.get("answer", ""),
        "sources": get_sources(result),
        "total_ms": result.get("total_time_ms", 0),
        "comp_ratio": comp_data.get("ratio"),
        "comp_method": comp_data.get("method"),
        "compression": comp_data,
        "sub_queries": sub_queries,
        "gen_ms": get_gen_ms(result),
    }


def print_result(r, indent=4):
    """Print a single pipeline result."""
    pad = " " * indent
    ratio_str = f"{r['comp_ratio']:.1%}" if r["comp_ratio"] is not None else "n/a"
    method_str = r["comp_method"] or "none"
    src_str = ", ".join(r["sources"]) if r["sources"] else "none"

    print(f"{pad}{C.BOLD}{r['pipeline']}{C.END}")
    print(f"{pad}  Status: {r['status']}  |  Compression: {method_str} ({ratio_str})"
          f"  |  Gen: {r['gen_ms']}ms  |  Total: {r['total_ms']}ms")
    print(f"{pad}  Sources: {src_str}")

    if r.get("sub_queries") and len(r["sub_queries"]) > 1:
        print(f"{pad}  Sub-queries: {r['sub_queries']}")

    if r.get("compression") and not r["compression"].get("skipped"):
        cd = r["compression"]
        print(f"{pad}  Chars: {cd.get('original_chars', '?')} -> {cd.get('compressed_chars', '?')}"
              f"  (sub_queries_used: {cd.get('sub_queries_used', 'n/a')})")

    # Truncated answer
    answer = r.get("answer") or ""
    if answer:
        wrapped = textwrap.shorten(answer, width=200, placeholder="...")
        print(f"{pad}  Answer: {C.DIM}{wrapped}{C.END}")
    print()


def main():
    print(f"\n{C.BOLD}{'='*70}")
    print("4-Way Compression Comparison: V2 vs V3(none) vs EXIT vs DGCC")
    print(f"{'='*70}{C.END}\n")

    # Load pipelines
    print("Loading V2 pipeline...", end=" ", flush=True)
    v2 = V2Pipeline()
    print("done")

    print("Loading documents for V3...", end=" ", flush=True)
    documents = load_documents("data/documents_with_metadata.json")
    print(f"done ({len(documents)} docs)\n")

    all_results = {}

    for q in QUERIES:
        qid = q["id"]
        query_text = q["query"]
        qtype = q["type"]
        expected = q["expected_sources"]

        print(f"{C.BOLD}{C.CYAN}{'_'*70}")
        print(f"  {qid} ({qtype}): {query_text}")
        print(f"  Expected sources: {expected}")
        print(f"{'_'*70}{C.END}\n")

        results = []

        # 1. V2
        print(f"  Running V2...", end=" ", flush=True)
        r_v2 = run_v2(v2, query_text)
        print(f"{r_v2['total_ms']}ms")
        results.append(r_v2)

        # 2. V3 no compression
        print(f"  Running V3 (no compression)...", end=" ", flush=True)
        r_none = run_v3(documents, query_text, compress_mode=False)
        print(f"{r_none['total_ms']}ms")
        results.append(r_none)

        # 3. V3 + EXIT
        print(f"  Running V3 + EXIT...", end=" ", flush=True)
        r_exit = run_v3(documents, query_text, compress_mode="exit")
        print(f"{r_exit['total_ms']}ms")
        results.append(r_exit)

        # 4. V3 + DGCC
        print(f"  Running V3 + DGCC...", end=" ", flush=True)
        r_dgcc = run_v3(documents, query_text, compress_mode="dgcc")
        print(f"{r_dgcc['total_ms']}ms")
        results.append(r_dgcc)

        print()
        for r in results:
            print_result(r)

        all_results[qid] = results

    # Summary table
    print(f"\n{C.BOLD}{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}{C.END}\n")

    header = f"{'Query':<6} {'Type':<11} {'Pipeline':<15} {'Ratio':>7} {'Gen(ms)':>8} {'Total(ms)':>10} {'Sources'}"
    print(header)
    print("-" * 80)

    for q in QUERIES:
        qid = q["id"]
        for i, r in enumerate(all_results[qid]):
            ratio_str = f"{r['comp_ratio']:.1%}" if r["comp_ratio"] is not None else "n/a"
            src_str = ",".join(r["sources"][:3]) if r["sources"] else "none"
            qtype = q["type"] if i == 0 else ""
            qid_str = qid if i == 0 else ""
            gen_str = str(r["gen_ms"]) if r["gen_ms"] else "n/a"
            print(f"{qid_str:<6} {qtype:<11} {r['pipeline']:<15} {ratio_str:>7} {gen_str:>8} {r['total_ms']:>10} {src_str}")
        print()

    # Key observations
    print(f"{C.BOLD}Key observations:{C.END}")
    for q in QUERIES:
        qid = q["id"]
        results = all_results[qid]
        exit_r = next((r for r in results if "EXIT" in r["pipeline"]), None)
        dgcc_r = next((r for r in results if "DGCC" in r["pipeline"]), None)
        if exit_r and dgcc_r and exit_r["comp_ratio"] and dgcc_r["comp_ratio"]:
            diff = dgcc_r["comp_ratio"] - exit_r["comp_ratio"]
            direction = "more" if diff > 0 else "less"
            print(f"  {qid} ({q['type']}): DGCC keeps {abs(diff):.1%} {direction} text than EXIT"
                  f"  (EXIT {exit_r['comp_ratio']:.1%} vs DGCC {dgcc_r['comp_ratio']:.1%})")

    # Save results
    output_path = "eval/compression_comparison_results.json"
    serializable = {}
    for qid, results in all_results.items():
        serializable[qid] = []
        for r in results:
            sr = dict(r)
            sr["answer"] = (sr.get("answer") or "")[:500]
            serializable[qid].append(sr)
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n{C.DIM}Results saved to {output_path}{C.END}")


if __name__ == "__main__":
    main()
