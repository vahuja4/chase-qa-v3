#!/usr/bin/env python3
"""
Simple Evaluation Interface

Usage:
    python eval/run_eval.py              # Run 10 sample queries
    python eval/run_eval.py --all        # Run all queries
    python eval/run_eval.py -n 20        # Run 20 queries
    python eval/run_eval.py --fast       # Fast mode: skip multi-turn and ambiguous
    python eval/run_eval.py --type multi_turn -n 3  # Run 3 multi-turn queries
"""

import os
import sys
import json
import argparse
import time
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Will be set based on --debug flag
def setup_quiet_mode(debug=False):
    if not debug:
        os.environ["LLM_QUIET"] = "1"
        os.environ["RETRIEVER_QUIET"] = "1"

# Colors
class C:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BOLD = '\033[1m'
    END = '\033[0m'


def run_pipeline(qa, question, conversation_history=None):
    """Run pipeline and return result."""
    return qa.answer(question, conversation_history=conversation_history)


def run_multi_turn(qa, query, verbose=False, debug=False):
    """Run a multi-turn query through all its turns."""
    turns = query.get("turns", [])
    if not turns:
        return {"status": "error", "answer": "No turns in query"}

    history = []
    r = None

    for i, turn in enumerate(turns):
        # Handle different turn formats
        if isinstance(turn, dict):
            question = turn.get("user_query") or turn.get("question") or str(turn)
        else:
            question = str(turn)

        try:
            r = qa.answer(question, conversation_history=history if history else None)
            if verbose or debug:
                print(f"\n    Turn {i+1}: {question[:40]}... -> {r.get('status')}", flush=True)
            if debug and r:
                # Show query rewriting
                if r.get("query_was_rewritten"):
                    print(f"      Rewritten: {r.get('rewritten_query', '')[:60]}...", flush=True)
                # Show categories
                cats = r.get("detected_categories")
                if cats:
                    print(f"      Categories: {cats}", flush=True)
                # Show refusal reason if out of scope
                if r.get("status") == "out_of_scope":
                    print(f"      Refusal: {r.get('refusal_reason', 'N/A')}", flush=True)
                # Show sources if answered
                if r.get("status") in ("answered", "partial"):
                    sources = r.get("sources_used", [])[:2]
                    if sources:
                        titles = []
                        for s in sources:
                            if isinstance(s, dict):
                                titles.append(s.get('title', '?')[:30])
                            else:
                                titles.append(str(s)[:30])
                        print(f"      Sources: {titles}", flush=True)
        except Exception as e:
            r = {"status": "error", "answer": f"Turn {i+1} error: {e}"}
            if debug:
                import traceback
                traceback.print_exc()
            break

        # Get answer safely (may be None for out_of_scope)
        answer = ""
        if r:
            answer = r.get("answer") or r.get("refusal_reason") or ""

        # Update history
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

    # Return final result
    return r if r else {"status": "error", "answer": "No result"}


def judge_scope(expected_status, actual_status):
    """Non-LLM scope judge."""
    refusal = {"out_of_scope", "insufficient_context"}
    success = {"answered", "partial"}
    return (
        (expected_status in success and actual_status in success) or
        (expected_status in refusal and actual_status in refusal) or
        (expected_status == actual_status)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=10, help="Number of queries")
    parser.add_argument("--all", action="store_true", help="Run all queries")
    parser.add_argument("--fast", action="store_true", help="Fast mode (skip multi-turn, no LLM judges)")
    parser.add_argument("--type", type=str, help="Filter by query type (e.g., multi_turn, ambiguous, comparison)")
    parser.add_argument("--list-types", action="store_true", help="List available query types and exit")
    parser.add_argument("--show-pass", action="store_true", help="Show passing queries")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output (show multi-turn details)")
    parser.add_argument("--debug", action="store_true", help="Debug mode (show full pipeline logs)")
    args = parser.parse_args()

    # Set quiet mode unless debug
    setup_quiet_mode(debug=args.debug)

    # Load queries
    with open("eval/hard_eval_set.json") as f:
        queries = json.load(f).get("queries", [])

    # List types and exit
    if args.list_types:
        types = {}
        for q in queries:
            t = q.get("type", "unknown")
            types[t] = types.get(t, 0) + 1
        print(f"{C.BOLD}Available query types:{C.END}")
        for t, count in sorted(types.items()):
            print(f"  {t}: {count} queries")
        return

    # Filter by type (exact match, or prefix match with *)
    if args.type:
        if args.type.endswith("*"):
            prefix = args.type[:-1]
            queries = [q for q in queries if q.get("type", "").startswith(prefix)]
        else:
            queries = [q for q in queries if q.get("type") == args.type]
        if not queries:
            print(f"{C.RED}No queries found for type '{args.type}'{C.END}")
            print("Use --list-types to see available types")
            print("Tip: Use 'multi_turn*' to match multi_turn and multi_turn_varied")
            return

    # Filter for fast mode
    if args.fast:
        queries = [q for q in queries if q.get("type") not in ("multi_turn", "multi_turn_varied", "ambiguous", "ambiguous_varied")]

    # Sample
    if not args.all:
        random.seed(42)
        queries = random.sample(queries, min(args.n, len(queries)))

    print(f"{C.BOLD}Running evaluation ({len(queries)} queries)...{C.END}\n")

    # Load pipeline
    print("Loading pipeline...", end=" ", flush=True)
    from pipeline import ConversationalQA
    qa = ConversationalQA()
    print("done\n")

    # Run
    results = []
    failures = []
    start = time.time()

    for i, q in enumerate(queries):
        qtype = q.get("type", "unknown")
        expected = q.get("expected_status", "answered")
        is_multi_turn = qtype in ("multi_turn", "multi_turn_varied")

        # Get display question
        if is_multi_turn:
            turns = q.get("turns", [])
            if turns:
                first_turn = turns[0]
                first_q = first_turn.get("user_query") or first_turn.get("question") or str(first_turn)
            else:
                first_q = "?"
            question = f"[{len(turns)} turns] {first_q}"
        else:
            question = q.get("question", "")

        # Progress
        print(f"[{i+1}/{len(queries)}] {question[:50]}...", end=" ", flush=True)

        try:
            if is_multi_turn:
                r = run_multi_turn(qa, q, verbose=args.verbose, debug=args.debug)
            else:
                r = run_pipeline(qa, q.get("question", ""))
            actual = r.get("status", "error") if r else "error"
            answer = r.get("answer", "") if r else ""
            passed = judge_scope(expected, actual)
        except Exception as e:
            actual = f"error: {e}"
            answer = ""
            passed = False

        # Result
        result = {
            "query": question,
            "type": qtype,
            "expected": expected,
            "actual": actual,
            "answer": answer[:150] if answer else None,
            "passed": passed
        }
        results.append(result)

        if passed:
            print(f"{C.GREEN}PASS{C.END} [{actual}]")
        else:
            print(f"{C.RED}FAIL{C.END} [{actual}] (expected {expected})")
            failures.append(result)

    elapsed = time.time() - start

    # Summary
    print(f"\n{'='*60}")
    print(f"{C.BOLD}SUMMARY{C.END}")
    print(f"{'='*60}")
    print(f"Total: {len(results)} | Passed: {len(results) - len(failures)} | Failed: {len(failures)}")
    print(f"Time: {elapsed:.1f}s ({elapsed/len(results):.1f}s per query)")
    print(f"Pass rate: {C.GREEN if len(failures) == 0 else C.RED}{(len(results)-len(failures))/len(results)*100:.0f}%{C.END}")

    if failures:
        print(f"\n{C.BOLD}{C.RED}FAILURES:{C.END}")
        for f in failures:
            print(f"  • [{f['type']}] {f['query'][:50]}...")
            print(f"    Expected: {f['expected']}, Got: {f['actual']}")
            if f['answer']:
                print(f"    Answer: {f['answer'][:80]}...")


if __name__ == "__main__":
    main()
