#!/usr/bin/env python3
"""
3-way compression eval scored by instance-specific binary rubrics.

Runs each in-scope query through 3 V3 pipeline modes:
  1. V3 (no compression)  — compress=False
  2. V3 + EXIT            — compress="exit"
  3. V3 + adaptive        — compress=True (EXIT for single-hop, DGCC for multi-hop)

Each answer is scored against the rubric from rubrics.json using Claude Haiku
as the judge. Each criterion is binary pass/fail. Final score = sum of passed
criterion points / max_score.

Output: eval/rubric_eval_results.json
"""

import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
JUDGE_MODEL = "claude-haiku-4-5-20251001"
JUDGE_MAX_TOKENS = 1500
JUDGE_TEMPERATURE = 0

EVAL_DIR = Path(__file__).parent
RUBRICS_FILE = EVAL_DIR / "rubrics.json"
HELD_OUT_RUBRICS = EVAL_DIR / "held_out_rubrics.json"
DEV_EVAL = EVAL_DIR / "dev_eval_set.json"
TEST_EVAL = EVAL_DIR / "test_eval_set.json"
HELD_OUT_EVAL = EVAL_DIR / "held_out_eval_set.json"
OUTPUT_FILE = EVAL_DIR / "rubric_eval_results.json"
HELD_OUT_OUTPUT = EVAL_DIR / "held_out_rubric_eval_results.json"

PIPELINE_MODES = [
    {"name": "V3", "compress": False},
]

# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = """You are an evaluation judge for a financial education Q&A system. You will be given:
1. A user query
2. A system-generated answer
3. A list of evaluation criteria

For EACH criterion, determine if the answer PASSES or FAILS:
- PASS: The answer contains the information described in the criterion (exact wording not required — semantic equivalence counts).
- FAIL: The answer does NOT contain the information, or contains contradictory information.

Be strict but fair:
- Paraphrases and synonyms count as PASS (e.g., "annual percentage yield" = "APY").
- Partial coverage counts as FAIL (e.g., if criterion says "mentions A, B, and C" and answer only mentions A and B).
- If the answer is truncated/cut off, only judge what is actually present.

Return ONLY valid JSON (no markdown fences):
{
  "judgments": [
    {"id": "C1", "pass": true, "reason": "brief explanation"},
    {"id": "C2", "pass": false, "reason": "brief explanation"},
    ...
  ]
}"""

JUDGE_USER_TEMPLATE = """Query: {query}

System Answer: {answer}

Evaluation Criteria:
{criteria_text}

Judge each criterion as pass or fail."""

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def call_haiku(system: str, user: str) -> str:
    """Call Claude Haiku for judging."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=JUDGE_TEMPERATURE,
        system=system,
        messages=[{"role": "user", "content": user}]
    )
    return response.content[0].text.strip()


def parse_judge_json(text: str) -> dict:
    """Parse JSON from judge response."""
    import re
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------
def _load_documents():
    """Load document corpus (cached)."""
    if not hasattr(_load_documents, "_cache"):
        docs_path = Path(__file__).resolve().parent.parent / "data" / "documents_with_metadata.json"
        with open(docs_path) as f:
            _load_documents._cache = json.load(f)
    return _load_documents._cache


def run_pipeline(query: str, compress) -> dict:
    """Run V3 pipeline and return result dict."""
    from src.v3.pipeline import answer as v3_answer

    documents = _load_documents()
    t0 = time.time()
    result = v3_answer(query, documents=documents, compress=compress, skip_verification=True)
    elapsed_ms = int((time.time() - t0) * 1000)

    answer_text = result.get("answer", "")
    sources = [s.get("doc_id", "") for s in result.get("sources", [])]
    sub_queries = result.get("sub_queries", [])
    compression = result.get("compression", {})
    status = result.get("status", "unknown")

    return {
        "answer": answer_text,
        "sources": sources,
        "sub_queries": sub_queries,
        "compression": compression,
        "status": status,
        "total_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_answer(query: str, answer: str, rubric: dict) -> dict:
    """Score a single answer against its rubric using Haiku judge."""
    criteria = rubric["criteria"]

    # Format criteria for judge
    criteria_lines = []
    for c in criteria:
        criteria_lines.append(f"- {c['id']} [{c['type']}, {c['points']}pt]: {c['description']}")
    criteria_text = "\n".join(criteria_lines)

    user_msg = JUDGE_USER_TEMPLATE.format(
        query=query,
        answer=answer,
        criteria_text=criteria_text,
    )

    raw = call_haiku(JUDGE_SYSTEM, user_msg)
    result = parse_judge_json(raw)

    # Compute score
    judgments = {j["id"]: j for j in result["judgments"]}
    scored_criteria = []
    total_earned = 0
    for c in criteria:
        j = judgments.get(c["id"], {"pass": False, "reason": "not judged"})
        earned = c["points"] if j.get("pass", False) else 0
        total_earned += earned
        scored_criteria.append({
            "id": c["id"],
            "description": c["description"],
            "type": c["type"],
            "points": c["points"],
            "pass": j.get("pass", False),
            "earned": earned,
            "reason": j.get("reason", ""),
        })

    max_score = rubric["max_score"]
    pct = (total_earned / max_score * 100) if max_score > 0 else 0

    return {
        "score": total_earned,
        "max_score": max_score,
        "pct": round(pct, 1),
        "criteria": scored_criteria,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_queries_with_rubrics(held_out: bool = False) -> list:
    """Load in-scope queries that have rubrics."""
    rubrics_path = HELD_OUT_RUBRICS if held_out else RUBRICS_FILE
    with open(rubrics_path) as f:
        rubrics = json.load(f)

    if held_out:
        eval_sets = [(HELD_OUT_EVAL, "held_out")]
    else:
        eval_sets = [(DEV_EVAL, "dev"), (TEST_EVAL, "test")]

    queries = []
    for eval_path, prefix in eval_sets:
        if not eval_path.exists():
            continue
        with open(eval_path) as f:
            data = json.load(f)
        for item in data:
            qid = f"{prefix}_Q{item['id']}"
            if qid in rubrics and "criteria" in rubrics[qid]:
                queries.append({
                    "id": qid,
                    "query": item["query"],
                    "rubric": rubrics[qid],
                    "golden_sources": [s["doc_id"] for s in item.get("sources", [])],
                })

    return queries


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Rubric evaluation")
    parser.add_argument("--held-out", action="store_true",
                        help="Evaluate held-out eval set")
    args = parser.parse_args()

    queries = load_queries_with_rubrics(held_out=args.held_out)
    print(f"Running 3-way rubric eval on {len(queries)} queries × {len(PIPELINE_MODES)} modes")
    print(f"Judge: {JUDGE_MODEL}")
    print(f"{'='*70}")

    results = {}

    for i, q in enumerate(queries):
        qid = q["id"]
        query_text = q["query"]
        rubric = q["rubric"]
        print(f"\n[{i+1}/{len(queries)}] {qid}: {query_text[:55]}...")

        query_results = []

        for mode in PIPELINE_MODES:
            mode_name = mode["name"]
            compress = mode["compress"]
            print(f"  {mode_name}...", end="", flush=True)

            try:
                # Run pipeline
                pipeline_result = run_pipeline(query_text, compress=compress)

                if pipeline_result["status"] in ("out_of_scope", "needs_clarification"):
                    # Can't score OOS/vague responses against rubric
                    print(f" [{pipeline_result['status']}]")
                    query_results.append({
                        "mode": mode_name,
                        "compress": str(compress),
                        "status": pipeline_result["status"],
                        "answer": pipeline_result["answer"],
                        "total_ms": pipeline_result["total_ms"],
                        "score": 0,
                        "max_score": rubric["max_score"],
                        "pct": 0,
                        "criteria": [],
                    })
                    continue

                # Score against rubric
                scoring = score_answer(query_text, pipeline_result["answer"], rubric)

                print(f" {scoring['pct']:5.1f}% ({scoring['score']}/{scoring['max_score']}) "
                      f"[{pipeline_result['total_ms']/1000:.1f}s]")

                query_results.append({
                    "mode": mode_name,
                    "compress": str(compress),
                    "status": pipeline_result["status"],
                    "answer": pipeline_result["answer"],
                    "sources": pipeline_result["sources"],
                    "sub_queries": pipeline_result["sub_queries"],
                    "compression": pipeline_result["compression"],
                    "total_ms": pipeline_result["total_ms"],
                    "score": scoring["score"],
                    "max_score": scoring["max_score"],
                    "pct": scoring["pct"],
                    "criteria": scoring["criteria"],
                })

            except Exception as e:
                print(f" ERROR: {e}")
                query_results.append({
                    "mode": mode_name,
                    "compress": str(compress),
                    "status": "error",
                    "error": str(e),
                    "score": 0,
                    "max_score": rubric["max_score"],
                    "pct": 0,
                })

        results[qid] = query_results

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}\n")

    mode_scores = {m["name"]: [] for m in PIPELINE_MODES}
    mode_times = {m["name"]: [] for m in PIPELINE_MODES}

    for qid, qr_list in results.items():
        for qr in qr_list:
            mode = qr["mode"]
            if qr.get("status") not in ("out_of_scope", "needs_clarification", "error"):
                mode_scores[mode].append(qr["pct"])
                mode_times[mode].append(qr.get("total_ms", 0))

    print(f"{'Mode':<20s} {'Avg %':>8s} {'Med %':>8s} {'Avg ms':>8s} {'N':>4s}")
    print("-" * 52)
    for mode_name in [m["name"] for m in PIPELINE_MODES]:
        scores = mode_scores[mode_name]
        times = mode_times[mode_name]
        if scores:
            avg_s = sum(scores) / len(scores)
            med_s = sorted(scores)[len(scores)//2]
            avg_t = sum(times) / len(times)
            print(f"{mode_name:<20s} {avg_s:>7.1f}% {med_s:>7.1f}% {avg_t:>7.0f} {len(scores):>4d}")

    # Per-query breakdown
    print(f"\n{'Query':<12s} {'Score':>8s} {'Time':>8s}")
    print("-" * 32)
    for qid, qr_list in results.items():
        for qr in qr_list:
            if qr.get("status") not in ("out_of_scope", "needs_clarification", "error"):
                print(f"{qid:<12s} {qr['pct']:>6.1f}%  {qr.get('total_ms', 0)/1000:>6.1f}s")
            else:
                print(f"{qid:<12s} {'['+qr['status']+']':>8s}")

    # Save results
    output_path = HELD_OUT_OUTPUT if args.held_out else OUTPUT_FILE
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
