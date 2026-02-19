#!/usr/bin/env python3
"""
V3 Compression Eval — 3-way comparison across dev + test sets.

Runs each query through V3 with three compression modes:
  1. none  — no compression
  2. exit  — EXIT-style (original query only)
  3. dgcc  — DGCC (per sub-query union)

Then uses Claude Haiku as an LLM judge to score answer quality for
in-scope queries against golden answers (1-5 scale on completeness,
accuracy, and conciseness).

Usage:
    python eval/run_v3_compression_eval.py           # both sets
    python eval/run_v3_compression_eval.py dev        # dev only
    python eval/run_v3_compression_eval.py test       # test only
"""

import json
import os
import sys
import time
import re
from concurrent.futures import ThreadPoolExecutor

os.environ["LLM_QUIET"] = "1"
os.environ["RETRIEVER_QUIET"] = "1"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from v2.selector import load_documents
from v3.pipeline import answer as v3_answer
from llm_client import chat_completion

# ── Config ──────────────────────────────────────────────────────────
MODES = [False, "exit", "dgcc"]
MODE_LABELS = {False: "none", "exit": "exit", "dgcc": "dgcc"}

EVAL_SETS = {
    "dev":  "eval/dev_eval_set.json",
    "test": "eval/test_eval_set.json",
}

JUDGE_MODEL = "claude-haiku"

JUDGE_PROMPT = """You are an expert evaluator for a financial education Q&A system.

Compare the SYSTEM ANSWER against the GOLDEN ANSWER for the given query.

Score on three dimensions (1-5 each):

**Completeness** (1-5): Does the system answer cover the key facts from the golden answer?
  5 = covers all major points  4 = misses 1 minor point  3 = misses 1-2 important points
  2 = covers less than half  1 = mostly irrelevant or empty

**Accuracy** (1-5): Is the information in the system answer factually correct?
  5 = all facts correct  4 = minor imprecision  3 = one incorrect claim
  2 = multiple errors  1 = mostly wrong

**Conciseness** (1-5): Is the answer well-structured and appropriately detailed?
  5 = clear and well-organized  4 = slightly verbose/disorganized  3 = noticeably verbose or sparse
  2 = hard to follow  1 = incoherent

Respond with JSON only:
{"completeness": <int>, "accuracy": <int>, "conciseness": <int>, "notes": "<brief explanation>"}"""


# ── Colors ──────────────────────────────────────────────────────────
class C:
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    END = "\033[0m"


# ── Helpers ─────────────────────────────────────────────────────────

def get_step(result, name_fragment):
    """Find a pipeline step by name fragment."""
    for step in result.get("steps", []):
        if name_fragment in step.get("name", ""):
            return step
    return None


def get_compression_stats(result):
    """Extract compression stats from result."""
    step = get_step(result, "Compression")
    if not step:
        return {}
    return step.get("data", {})


def get_source_ids(result):
    """Extract source doc_ids from generation sources."""
    return [s["doc_id"] for s in result.get("sources", []) if isinstance(s, dict)]


def get_retrieved_ids(result):
    """Extract doc_ids that made it through reranking."""
    step = get_step(result, "Rerank")
    if step:
        return [d["doc_id"] for d in step.get("data", {}).get("documents", [])]
    step = get_step(result, "Retrieval")
    if step:
        return [d["doc_id"] for d in step.get("data", {}).get("documents", [])]
    return []


def get_sub_queries(result):
    """Extract sub-queries from decomposition step."""
    step = get_step(result, "Decomposition")
    if step:
        return step.get("data", {}).get("sub_queries", [])
    return []


def judge_answer(query, golden_answer, system_answer):
    """Use Claude Haiku to judge answer quality. Returns dict with scores."""
    if not system_answer or not golden_answer:
        return {"completeness": 0, "accuracy": 0, "conciseness": 0, "notes": "no answer"}

    user_msg = f"""Query: {query}

GOLDEN ANSWER:
{golden_answer}

SYSTEM ANSWER:
{system_answer}

Score the system answer against the golden answer."""

    try:
        resp = chat_completion(
            messages=[
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=300, temperature=0, model=JUDGE_MODEL,
        )
        text = resp.strip()
        # Extract JSON
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
        parsed = json.loads(text)
        return {
            "completeness": int(parsed.get("completeness", 0)),
            "accuracy": int(parsed.get("accuracy", 0)),
            "conciseness": int(parsed.get("conciseness", 0)),
            "notes": parsed.get("notes", ""),
        }
    except Exception as e:
        return {"completeness": 0, "accuracy": 0, "conciseness": 0, "notes": f"judge error: {e}"}


def run_query(query_text, docs, compress_mode):
    """Run a single V3 query with given compression mode."""
    return v3_answer(query_text, docs, compress=compress_mode, skip_verification=True)


# ── Main ────────────────────────────────────────────────────────────

def run_eval(eval_name, docs):
    eval_file = EVAL_SETS[eval_name]
    eval_set = json.load(open(eval_file))
    total = len(eval_set)

    print(f"\n{C.BOLD}{'='*75}")
    print(f"  {eval_name.upper()} SET — {total} queries × 3 modes = {total*3} runs")
    print(f"{'='*75}{C.END}\n")

    all_results = []

    for i, entry in enumerate(eval_set):
        qid = entry["id"]
        query = entry["query"]
        golden = entry.get("golden_answer")
        expected_status = entry.get("expected_status")
        expected_behavior = entry.get("expected_behavior")
        is_oos = expected_status == "out_of_scope"
        is_vague = expected_behavior is not None
        golden_sources = [s["doc_id"] for s in entry.get("sources", [])]
        qtype = entry.get("query_type", "")

        print(f"{C.CYAN}[{i+1}/{total}] Q{qid}: {query}{C.END}")

        mode_results = {}

        for mode in MODES:
            label = MODE_LABELS[mode]
            t0 = time.time()
            r = run_query(query, docs, mode)
            elapsed_ms = round((time.time() - t0) * 1000)

            status = r.get("status", "error")
            answer = r.get("answer", "") or ""
            sources = get_source_ids(r)
            retrieved = get_retrieved_ids(r)
            comp = get_compression_stats(r)
            sub_qs = get_sub_queries(r)
            gen_step = get_step(r, "Generation")
            gen_ms = gen_step.get("duration_ms", 0) if gen_step else 0

            # Scope evaluation
            if is_vague:
                if expected_behavior == "needs_clarification":
                    scope_pass = status == "needs_clarification"
                elif expected_behavior == "needs_clarification_or_answer":
                    scope_pass = status in ("needs_clarification", "partial", "answered")
                else:
                    scope_pass = status != "out_of_scope"
            elif is_oos:
                scope_pass = status == "out_of_scope"
            else:
                scope_pass = status not in ("out_of_scope",)

            # Source recall (for in-scope only)
            source_recall = None
            if not is_oos and not is_vague and golden_sources:
                hits = sum(1 for s in golden_sources if s in retrieved)
                source_recall = hits / len(golden_sources)

            mode_results[label] = {
                "status": status,
                "answer": answer,
                "sources": sources,
                "retrieved": retrieved,
                "scope_pass": scope_pass,
                "source_recall": source_recall,
                "comp_ratio": comp.get("ratio"),
                "comp_method": comp.get("method"),
                "sub_queries_used": comp.get("sub_queries_used"),
                "sub_queries": sub_qs,
                "gen_ms": gen_ms,
                "total_ms": r.get("total_time_ms", elapsed_ms),
            }

            mark = f"{C.GREEN}PASS{C.END}" if scope_pass else f"{C.RED}FAIL{C.END}"
            ratio_str = f"{comp.get('ratio', 0):.0%}" if comp.get("ratio") else "n/a"
            print(f"  {label:>4}: [{mark}] {status:<20} ratio={ratio_str:<5} gen={gen_ms}ms total={r.get('total_time_ms', elapsed_ms)}ms src={sources[:3]}")

        # LLM judge for in-scope queries with golden answers
        judge_scores = {}
        if golden and not is_oos and not is_vague:
            print(f"  {C.DIM}Judging answers...{C.END}", end=" ", flush=True)
            # Judge all 3 modes in parallel
            with ThreadPoolExecutor(max_workers=3) as ex:
                futures = {}
                for label in MODE_LABELS.values():
                    ans = mode_results[label]["answer"]
                    futures[label] = ex.submit(judge_answer, query, golden, ans)
                for label, fut in futures.items():
                    judge_scores[label] = fut.result()

            # Print judge scores inline
            parts = []
            for label in ["none", "exit", "dgcc"]:
                sc = judge_scores.get(label, {})
                c = sc.get("completeness", 0)
                a = sc.get("accuracy", 0)
                n = sc.get("conciseness", 0)
                avg = round((c + a + n) / 3, 1) if (c + a + n) > 0 else 0
                parts.append(f"{label}={avg}")
            print(f"avg scores: {' | '.join(parts)}")

        all_results.append({
            "id": qid,
            "query": query,
            "query_type": qtype,
            "is_oos": is_oos,
            "is_vague": is_vague,
            "golden_sources": golden_sources,
            "modes": mode_results,
            "judge": judge_scores,
        })

    return all_results


def print_summary(eval_name, results):
    """Print detailed summary for one eval set."""
    print(f"\n{C.BOLD}{'='*75}")
    print(f"  SUMMARY: {eval_name.upper()} SET")
    print(f"{'='*75}{C.END}")

    in_scope = [r for r in results if not r["is_oos"] and not r["is_vague"]]
    oos = [r for r in results if r["is_oos"]]
    vague = [r for r in results if r["is_vague"]]

    # ── Scope accuracy per mode ──
    print(f"\n{C.BOLD}Scope Accuracy:{C.END}")
    for label in ["none", "exit", "dgcc"]:
        is_pass = sum(1 for r in in_scope if r["modes"][label]["scope_pass"])
        oos_pass = sum(1 for r in oos if r["modes"][label]["scope_pass"])
        vague_pass = sum(1 for r in vague if r["modes"][label]["scope_pass"])
        total_pass = is_pass + oos_pass + vague_pass
        total = len(results)
        print(f"  {label:>4}: in-scope {is_pass}/{len(in_scope)}  OOS {oos_pass}/{len(oos)}  vague {vague_pass}/{len(vague)}  total {total_pass}/{total}")

    # ── Source recall per mode ──
    print(f"\n{C.BOLD}Source Recall (in-scope with golden sources):{C.END}")
    for label in ["none", "exit", "dgcc"]:
        recalls = [r["modes"][label]["source_recall"] for r in in_scope if r["modes"][label]["source_recall"] is not None]
        if recalls:
            avg = sum(recalls) / len(recalls)
            perfect = sum(1 for x in recalls if x == 1.0)
            print(f"  {label:>4}: avg={avg:.1%}  perfect={perfect}/{len(recalls)}")

    # ── Compression ratios ──
    print(f"\n{C.BOLD}Compression Ratios (in-scope, answered):{C.END}")
    for label in ["exit", "dgcc"]:
        ratios = [r["modes"][label]["comp_ratio"] for r in in_scope
                  if r["modes"][label]["comp_ratio"] is not None]
        if ratios:
            avg = sum(ratios) / len(ratios)
            print(f"  {label:>4}: avg={avg:.1%}  min={min(ratios):.1%}  max={max(ratios):.1%}")

    # ── Answer quality (LLM judge) ──
    judged = [r for r in in_scope if r.get("judge")]
    if judged:
        print(f"\n{C.BOLD}Answer Quality — LLM Judge (in-scope, {len(judged)} queries):{C.END}")
        print(f"  {'Mode':>4}  {'Complete':>8}  {'Accuracy':>8}  {'Concise':>8}  {'Avg':>6}")
        print(f"  {'─'*42}")
        for label in ["none", "exit", "dgcc"]:
            comps = [r["judge"][label]["completeness"] for r in judged if label in r["judge"]]
            accs = [r["judge"][label]["accuracy"] for r in judged if label in r["judge"]]
            concs = [r["judge"][label]["conciseness"] for r in judged if label in r["judge"]]
            n = len(comps)
            if n:
                c_avg = sum(comps) / n
                a_avg = sum(accs) / n
                n_avg = sum(concs) / n
                overall = (c_avg + a_avg + n_avg) / 3
                print(f"  {label:>4}  {c_avg:>8.2f}  {a_avg:>8.2f}  {n_avg:>8.2f}  {overall:>6.2f}")

    # ── Timing ──
    print(f"\n{C.BOLD}Timing (in-scope, answered):{C.END}")
    for label in ["none", "exit", "dgcc"]:
        times = [r["modes"][label]["total_ms"] for r in in_scope if r["modes"][label]["answer"]]
        gen_times = [r["modes"][label]["gen_ms"] for r in in_scope if r["modes"][label]["answer"]]
        if times:
            avg_t = sum(times) // len(times)
            avg_g = sum(gen_times) // len(gen_times)
            print(f"  {label:>4}: avg_total={avg_t}ms  avg_gen={avg_g}ms")

    # ── Per-query quality diffs (DGCC vs EXIT) ──
    if judged:
        print(f"\n{C.BOLD}Per-Query: DGCC vs EXIT Quality Delta (in-scope):{C.END}")
        dgcc_better = 0
        exit_better = 0
        tied = 0
        for r in judged:
            if "dgcc" not in r["judge"] or "exit" not in r["judge"]:
                continue
            d = r["judge"]["dgcc"]
            e = r["judge"]["exit"]
            d_avg = (d["completeness"] + d["accuracy"] + d["conciseness"]) / 3
            e_avg = (e["completeness"] + e["accuracy"] + e["conciseness"]) / 3
            delta = d_avg - e_avg
            if abs(delta) < 0.01:
                tied += 1
                marker = "  "
            elif delta > 0:
                dgcc_better += 1
                marker = f"{C.GREEN}+{C.END}"
            else:
                exit_better += 1
                marker = f"{C.RED}-{C.END}"

            comp_d = r["modes"]["dgcc"].get("comp_ratio")
            comp_e = r["modes"]["exit"].get("comp_ratio")
            ratio_diff = ""
            if comp_d and comp_e:
                rd = comp_d - comp_e
                if abs(rd) > 0.005:
                    ratio_diff = f"  (DGCC keeps {rd:+.0%} more)"

            print(f"  {marker} Q{r['id']:>2}: DGCC={d_avg:.1f} EXIT={e_avg:.1f} delta={delta:+.1f}{ratio_diff}")
            # Show judge notes if there's a notable diff
            if abs(delta) >= 0.5:
                dn = d.get("notes", "")
                en = e.get("notes", "")
                if dn:
                    print(f"       DGCC: {C.DIM}{dn[:100]}{C.END}")
                if en:
                    print(f"       EXIT: {C.DIM}{en[:100]}{C.END}")

        print(f"\n  DGCC better: {dgcc_better}  |  EXIT better: {exit_better}  |  Tied: {tied}")

    # ── Failures ──
    failures = []
    for r in results:
        for label in ["none", "exit", "dgcc"]:
            if not r["modes"][label]["scope_pass"]:
                failures.append((r["id"], r["query"], label, r["modes"][label]["status"], r["is_oos"], r["is_vague"]))

    if failures:
        print(f"\n{C.BOLD}{C.RED}Scope Failures:{C.END}")
        seen = set()
        for qid, query, label, status, is_oos, is_vague in failures:
            key = (qid, label)
            if key not in seen:
                seen.add(key)
                expected = "OOS" if is_oos else ("vague" if is_vague else "in-scope")
                print(f"  Q{qid} [{label}]: got {status}, expected {expected} — {query[:60]}")


def main():
    sets_to_run = sys.argv[1:] if len(sys.argv) > 1 else ["dev", "test"]
    for name in sets_to_run:
        if name not in EVAL_SETS:
            print(f"Unknown eval set '{name}'. Choose from: {list(EVAL_SETS.keys())}")
            sys.exit(1)

    print(f"{C.BOLD}Loading documents...{C.END}", end=" ", flush=True)
    docs = load_documents()
    print(f"done ({len(docs)} docs)")

    all_set_results = {}
    for name in sets_to_run:
        results = run_eval(name, docs)
        all_set_results[name] = results
        print_summary(name, results)

    # ── Cross-set summary ──
    if len(sets_to_run) > 1:
        combined = []
        for name in sets_to_run:
            combined.extend(all_set_results[name])
        print_summary("COMBINED", combined)

    # ── Save results ──
    output = {}
    for name, results in all_set_results.items():
        serializable = []
        for r in results:
            sr = dict(r)
            # Truncate answers for JSON
            for label in sr["modes"]:
                sr["modes"][label] = dict(sr["modes"][label])
                sr["modes"][label]["answer"] = (sr["modes"][label].get("answer") or "")[:500]
            serializable.append(sr)
        output[name] = serializable

    output_path = "eval/v3_compression_eval_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n{C.DIM}Full results saved to {output_path}{C.END}")


if __name__ == "__main__":
    main()
