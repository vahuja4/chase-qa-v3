"""
Compare V2 Pipeline vs Graph-RAG Pipeline

Runs the same queries through both pipelines and compares timings.
Run: python src/v2/graph_rag/compare_pipelines.py
"""

import json
import time
import sys
import importlib.util
from pathlib import Path

# Import v2 modules by path to avoid conflicts
_v2_path = Path(__file__).parent.parent.resolve()
_src_path = Path(__file__).parent.parent.parent.resolve()

sys.path.insert(0, str(_src_path))
sys.path.insert(0, str(Path(__file__).parent))

from graph_retriever import GraphRetriever

# Import v2 pipeline
spec = importlib.util.spec_from_file_location("v2_pipeline", _v2_path / "pipeline.py")
v2_pipeline_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2_pipeline_mod)

# Import graph pipeline
spec2 = importlib.util.spec_from_file_location("graph_pipeline", Path(__file__).parent / "pipeline_graph.py")
graph_pipeline_mod = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(graph_pipeline_mod)


TEST_QUERIES = [
    "What credit score do I need for a mortgage?",
    "How does the 50/30/20 rule work?",
    "What's the difference between FHA and conventional loans?",
    "How do late payments affect my credit?",
]


def run_v2(query: str) -> dict:
    """Run standard V2 pipeline."""
    pipeline = v2_pipeline_mod.Pipeline()
    result = pipeline.answer(query)
    return result


def run_graph_rag(query: str) -> dict:
    """Run Graph-RAG pipeline."""
    pipeline = graph_pipeline_mod.GraphRAGPipeline()
    result = pipeline.process_query(query, skip_verification=True)
    return result


def format_timings(timings: dict) -> str:
    """Format timings dict into readable string."""
    parts = []
    for k, v in timings.items():
        if k != "total":
            parts.append(f"{k}: {v:.1f}s" if isinstance(v, float) else f"{k}: {v}s")
    return " | ".join(parts)


if __name__ == "__main__":
    print("=" * 80)
    print("PIPELINE COMPARISON: V2 (LLM Selection) vs Graph-RAG")
    print("=" * 80)
    print()

    all_v2_times = []
    all_graph_times = []

    for i, query in enumerate(TEST_QUERIES):
        print(f"[{i+1}/{len(TEST_QUERIES)}] {query}")
        print("-" * 70)

        # Run V2 pipeline
        print("  V2 Pipeline...")
        v2_result = run_v2(query)
        v2_timings = v2_result.get("debug", {}).get("timings", {})
        v2_total = v2_result.get("total_time_ms", 0) / 1000
        v2_status = v2_result["status"]
        v2_docs = v2_result.get("debug", {}).get("selected_docs", [])
        all_v2_times.append(v2_total)

        # Run Graph-RAG pipeline
        print("  Graph-RAG Pipeline...")
        graph_result = run_graph_rag(query)
        graph_timings = graph_result.get("timings", {})
        graph_total = graph_timings.get("total", 0)
        graph_status = graph_result["status"]
        graph_docs = graph_result.get("selected_docs", [])
        all_graph_times.append(graph_total)

        # Compare
        speedup = v2_total / graph_total if graph_total > 0 else 0
        print()
        print(f"  {'':12s} {'V2':>10s}  {'Graph-RAG':>10s}  {'Diff':>10s}")
        print(f"  {'─' * 50}")

        # Align stages
        all_stages = ["rewrite", "scope", "scope_category", "selection", "graph_retrieval",
                       "extraction", "generation", "verification"]

        for stage in all_stages:
            v2_val = v2_timings.get(stage)
            gr_val = graph_timings.get(stage)
            if v2_val is None and gr_val is None:
                continue
            v2_str = f"{v2_val:.1f}s" if v2_val is not None else "—"
            gr_str = f"{gr_val:.1f}s" if gr_val is not None else "—"

            diff = ""
            if v2_val is not None and gr_val is not None:
                d = gr_val - v2_val
                diff = f"{d:+.1f}s"

            label = stage.replace("_", " ").title()
            print(f"  {label:12s} {v2_str:>10s}  {gr_str:>10s}  {diff:>10s}")

        print(f"  {'─' * 50}")
        print(f"  {'TOTAL':12s} {v2_total:>9.1f}s  {graph_total:>9.1f}s  {graph_total - v2_total:>+9.1f}s  ({speedup:.1f}x)")
        print(f"  Status:      {v2_status:>10s}  {graph_status:>10s}")
        print(f"  Docs:        {len(v2_docs):>10d}  {len(graph_docs):>10d}")
        print()

    # Summary
    avg_v2 = sum(all_v2_times) / len(all_v2_times)
    avg_graph = sum(all_graph_times) / len(all_graph_times)
    avg_speedup = avg_v2 / avg_graph if avg_graph > 0 else 0

    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Average V2 time:        {avg_v2:.1f}s")
    print(f"  Average Graph-RAG time: {avg_graph:.1f}s")
    print(f"  Average speedup:        {avg_speedup:.1f}x")
    print(f"  Average time saved:     {avg_v2 - avg_graph:.1f}s")
    print()

    # Per-query summary table
    print(f"  {'Query':<50s} {'V2':>7s} {'Graph':>7s} {'Speed':>6s}")
    print(f"  {'─' * 75}")
    for i, query in enumerate(TEST_QUERIES):
        short_q = query[:48] + ".." if len(query) > 50 else query
        sp = all_v2_times[i] / all_graph_times[i] if all_graph_times[i] > 0 else 0
        print(f"  {short_q:<50s} {all_v2_times[i]:>6.1f}s {all_graph_times[i]:>6.1f}s {sp:>5.1f}x")
