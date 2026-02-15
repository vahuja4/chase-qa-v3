"""Run V3 eval with a specific embedding model.

Usage:
    python eval/run_v3_model_eval.py mpnet dev
    python eval/run_v3_model_eval.py minilm test
"""
import json
import sys
import time

sys.path.insert(0, "src")

model_key = sys.argv[1]
eval_name = sys.argv[2] if len(sys.argv) > 2 else "dev"

# Patch embedding model BEFORE pipeline imports
import v3.embeddings as emb
emb.EMBEDDING_MODEL = model_key
print(f"=== Embedding model: {model_key} ({emb.get_model_config(model_key)['hf_name']}) ===")
print(f"=== Embeddings path: {emb.embeddings_path_for()} ===\n")

from v2.selector import load_documents
from v3.pipeline import answer as v3_answer

EVAL_SETS = {
    "dev":  "eval/dev_eval_set.json",
    "test": "eval/test_eval_set.json",
}

def run_eval(eval_name="dev"):
    eval_file = EVAL_SETS[eval_name]
    results_file = f"eval/v3_{eval_name}_results_{model_key}.json"
    print(f"Running {eval_name} eval set: {eval_file}\n")

    docs = load_documents()
    eval_set = json.load(open(eval_file))

    results = []
    total = len(eval_set)

    for i, entry in enumerate(eval_set):
        qid = entry["id"]
        query = entry["query"]
        expected_status = entry.get("expected_status")
        expected_behavior = entry.get("expected_behavior")
        is_oos = expected_status == "out_of_scope"
        is_vague = expected_behavior is not None
        golden_sources = [s["doc_id"] for s in entry.get("sources", [])]

        print(f"\n[{i+1}/{total}] Q{qid}: {query}")

        t0 = time.time()
        r = v3_answer(query, docs)
        elapsed = time.time() - t0

        status = r.get("status")
        answer = r.get("answer", "")
        v3_sources = [s["doc_id"] for s in r.get("sources", [])]
        claims = r.get("claims", [])
        inferences = r.get("inferences", [])

        rerank_step = next((s for s in r.get("steps", []) if "Rerank" in s.get("name", "")), {})
        retrieval_step = next((s for s in r.get("steps", []) if "Retrieval" in s.get("name", "")), {})
        cutoff = rerank_step.get("data", {}).get("cutoff", {})
        retrieved_docs = [d["doc_id"] for d in rerank_step.get("data", {}).get("documents", [])]
        if not retrieved_docs:
            retrieved_docs = [d["doc_id"] for d in retrieval_step.get("data", {}).get("documents", [])]

        if is_vague:
            if expected_behavior == "needs_clarification":
                eval_result = "PASS" if status == "needs_clarification" else "FAIL"
            elif expected_behavior == "needs_clarification_or_answer":
                eval_result = "PASS" if status in ["needs_clarification", "partial", "answered"] else "FAIL"
            else:
                eval_result = "PASS" if status != "out_of_scope" else "FAIL"
            correct_scope = status != "out_of_scope"
            source_match = None
        elif is_oos:
            correct_scope = status == "out_of_scope"
            source_match = None
            eval_result = "PASS" if correct_scope else "FAIL"
        else:
            correct_scope = status not in ["out_of_scope"]
            source_match = all(s in retrieved_docs for s in golden_sources) if golden_sources else True
            has_answer = bool(answer)
            eval_result = "PASS" if (correct_scope and source_match and has_answer) else "FAIL"

        result = {
            "id": qid,
            "query": query,
            "expected_oos": is_oos,
            "is_vague": is_vague,
            "expected_behavior": expected_behavior,
            "status": status,
            "eval": eval_result,
            "correct_scope": correct_scope,
            "source_match": source_match,
            "golden_sources": golden_sources,
            "retrieved_docs": retrieved_docs,
            "v3_sources": v3_sources,
            "num_claims": len(claims),
            "num_inferences": len(inferences),
            "cutoff_method": cutoff.get("method", "n/a"),
            "cutoff_kept": cutoff.get("kept", "n/a"),
            "top_score": cutoff.get("top_score", "n/a"),
            "low_confidence": bool(cutoff.get("low_confidence", False)),
            "time_ms": r.get("total_time_ms", round(elapsed * 1000)),
            "answer_preview": (answer or "")[:200],
        }
        results.append(result)

        mark = "PASS" if eval_result == "PASS" else "FAIL"
        if is_vague:
            print(f"  [{mark}] VAGUE -> status={status} (expected {expected_behavior}) | {r.get('total_time_ms',0)}ms")
        elif is_oos:
            print(f"  [{mark}] OOS -> status={status} (expected out_of_scope)")
        else:
            src_mark = "Y" if source_match else "N"
            print(f"  [{mark}] status={status} | sources={src_mark} {retrieved_docs} | cutoff={cutoff.get('method','?')}(kept={cutoff.get('kept','?')}) | {r.get('total_time_ms',0)}ms")
            if not source_match:
                print(f"    MISSING: {set(golden_sources) - set(retrieved_docs)}")

    # Summary
    print("\n" + "="*70)
    print(f"SUMMARY ({eval_name} set) — model: {model_key}")
    print("="*70)

    in_scope = [r for r in results if not r["expected_oos"] and not r.get("is_vague")]
    oos = [r for r in results if r["expected_oos"]]
    vague = [r for r in results if r.get("is_vague")]

    is_pass = lambda r: r["eval"] == "PASS"

    print(f"\nIn-scope queries: {sum(1 for r in in_scope if is_pass(r))}/{len(in_scope)} passed")
    print(f"  Scope correct:    {sum(1 for r in in_scope if r['correct_scope'])}/{len(in_scope)}")
    print(f"  Source retrieved:  {sum(1 for r in in_scope if r['source_match'])}/{len(in_scope)}")
    print(f"  Has answer:       {sum(1 for r in in_scope if r['answer_preview'])}/{len(in_scope)}")

    print(f"\nOut-of-scope queries: {sum(1 for r in oos if is_pass(r))}/{len(oos)} passed")

    if vague:
        print(f"\nVague queries: {sum(1 for r in vague if is_pass(r))}/{len(vague)} passed")

    times = [r["time_ms"] for r in results]
    in_scope_times = [r["time_ms"] for r in in_scope if r["answer_preview"]]
    print(f"\nTiming (all):      median={sorted(times)[len(times)//2]}ms  avg={sum(times)//len(times)}ms")
    if in_scope_times:
        print(f"Timing (answered): median={sorted(in_scope_times)[len(in_scope_times)//2]}ms  avg={sum(in_scope_times)//len(in_scope_times)}ms")

    failures = [r for r in results if r["eval"] == "FAIL"]
    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for r in failures:
            print(f"  Q{r['id']}: {r['query']}")
            if r["expected_oos"]:
                print(f"    Expected OOS, got status={r['status']}")
            elif r.get("is_vague"):
                print(f"    Expected {r['expected_behavior']}, got status={r['status']}")
            else:
                reasons = []
                if not r["correct_scope"]: reasons.append("wrong scope")
                if not r["source_match"]: reasons.append(f"missing sources {set(r['golden_sources']) - set(r['retrieved_docs'])}")
                if not r["answer_preview"]: reasons.append("no answer")
                print(f"    Reason: {', '.join(reasons)}")
    else:
        print("\nNo failures!")

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {results_file}")

if __name__ == "__main__":
    run_eval(eval_name)
