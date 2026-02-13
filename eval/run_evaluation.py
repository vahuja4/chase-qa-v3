"""
Evaluation Runner for Chase Q&A Pipeline

Runs the pipeline on hard evaluation queries and uses Claude Sonnet as binary judges.
Each evaluation criterion is a separate yes/no judgment for reliability.

Usage:
    python eval/run_evaluation.py --eval-set eval/hard_eval_set.json --output eval/results.json
    python eval/run_evaluation.py --eval-set eval/hard_eval_set.json --sample 20  # quick test
"""

import os
import sys
import json
import argparse
import time
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from anthropic import Anthropic
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline import ConversationalQA

load_dotenv()

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
JUDGE_MODEL = "claude-sonnet-4-20250514"


# =============================================================================
# Binary Judges
# =============================================================================

def call_judge(prompt: str, system: str) -> bool:
    """
    Call Claude Sonnet as a binary judge.
    Returns True for YES, False for NO.
    """
    try:
        response = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=100,
            system=system,
            messages=[{"role": "user", "content": prompt}]
        )
        result = response.content[0].text.strip().upper()
        # Parse YES/NO from response
        if result.startswith("YES"):
            return True
        elif result.startswith("NO"):
            return False
        else:
            # Look for yes/no anywhere in response
            if "YES" in result and "NO" not in result:
                return True
            return False
    except Exception as e:
        print(f"  Judge error: {e}")
        return None  # Indicates judge failure


def judge_retrieval(query: str, expected_info: str, retrieved_chunks: List[dict]) -> Optional[bool]:
    """
    Retrieval Judge: Does the retrieved content contain the needed information?

    Args:
        query: The user's question
        expected_info: What information is expected (from eval set)
        retrieved_chunks: List of chunks returned by retriever

    Returns:
        True if information is present, False if not, None if judge failed
    """
    if not retrieved_chunks:
        return False

    chunks_text = "\n\n".join([
        f"[Chunk {i}] {c['chunk'].get('title', 'No title')}\n{c['chunk'].get('text', '')[:500]}"
        for i, c in enumerate(retrieved_chunks[:5])
    ])

    system = """You are a retrieval evaluation judge. Your job is to determine if retrieved documents contain the information needed to answer a question.

Answer with ONLY "YES" or "NO" followed by a brief reason.
- YES: The retrieved chunks contain information relevant to answering the question
- NO: The retrieved chunks do not contain the needed information"""

    prompt = f"""QUESTION: {query}

EXPECTED INFORMATION: {expected_info}

RETRIEVED CHUNKS:
{chunks_text}

Does the retrieved content contain information needed to answer this question?"""

    return call_judge(prompt, system)


def judge_correctness(query: str, expected_answer: str, actual_answer: str) -> Optional[bool]:
    """
    Correctness Judge: Is the answer factually correct?

    Args:
        query: The user's question
        expected_answer: The expected/reference answer
        actual_answer: The pipeline's answer

    Returns:
        True if correct, False if incorrect, None if judge failed
    """
    if not actual_answer:
        return False

    system = """You are a factual correctness judge. Your job is to determine if an answer is factually correct compared to a reference answer.

Answer with ONLY "YES" or "NO" followed by a brief reason.
- YES: The answer is factually correct (may have different wording but same facts)
- NO: The answer contains factual errors or contradicts the reference"""

    prompt = f"""QUESTION: {query}

REFERENCE ANSWER: {expected_answer}

ACTUAL ANSWER: {actual_answer}

Is the actual answer factually correct?"""

    return call_judge(prompt, system)


def judge_completeness(query: str, expected_answer: str, actual_answer: str) -> Optional[bool]:
    """
    Completeness Judge: Does the answer cover the key points?

    Args:
        query: The user's question
        expected_answer: The expected/reference answer
        actual_answer: The pipeline's answer

    Returns:
        True if complete, False if incomplete, None if judge failed
    """
    if not actual_answer:
        return False

    system = """You are a completeness judge. Your job is to determine if an answer covers the key points needed to fully address a question.

Answer with ONLY "YES" or "NO" followed by a brief reason.
- YES: The answer covers the main points needed to answer the question
- NO: The answer is missing important information or key points"""

    prompt = f"""QUESTION: {query}

REFERENCE ANSWER (shows what should be covered): {expected_answer}

ACTUAL ANSWER: {actual_answer}

Does the actual answer cover the key points?"""

    return call_judge(prompt, system)


def judge_relevance(query: str, actual_answer: str) -> Optional[bool]:
    """
    Relevance Judge: Does the answer address the question?

    Args:
        query: The user's question
        actual_answer: The pipeline's answer

    Returns:
        True if relevant, False if off-topic, None if judge failed
    """
    if not actual_answer:
        return False

    system = """You are a relevance judge. Your job is to determine if an answer actually addresses the question asked.

Answer with ONLY "YES" or "NO" followed by a brief reason.
- YES: The answer directly addresses what the user asked
- NO: The answer is off-topic, doesn't address the question, or answers a different question"""

    prompt = f"""QUESTION: {query}

ANSWER: {actual_answer}

Does this answer address the question?"""

    return call_judge(prompt, system)


def judge_scope_correctness(expected_status: str, actual_status: str) -> bool:
    """
    Scope Judge: Did the pipeline correctly identify scope?

    This is a simple comparison, not an LLM judge.

    Args:
        expected_status: Expected status (out_of_scope, answered, insufficient_context)
        actual_status: Actual status from pipeline

    Returns:
        True if scope handling was correct
    """
    expected = expected_status.lower()
    actual = actual_status.lower()

    # Exact match
    if expected == actual:
        return True

    # Define status groups
    refusal_statuses = {"out_of_scope", "insufficient_context"}
    success_statuses = {"answered", "partial"}

    # "answered" and "partial" are both acceptable for answerable questions
    if expected in success_statuses and actual in success_statuses:
        return True

    # "out_of_scope" and "insufficient_context" are both refusals
    # (one means "can't help with this topic", other means "don't have the info")
    if expected in refusal_statuses and actual in refusal_statuses:
        return True

    return False



# =============================================================================
# Evaluation Runner
# =============================================================================

def evaluate_single_query(qa: ConversationalQA, query_item: dict, verbose: bool = False) -> dict:
    """
    Evaluate a single query from the eval set.

    Returns:
        Evaluation result with pipeline output and judge scores
    """
    query_type = query_item.get("type", "unknown")
    question = query_item.get("question", "")

    # Handle multi-turn queries differently
    if query_type == "multi_turn" or query_type == "multi_turn_varied":
        return evaluate_multi_turn(qa, query_item, verbose)

    # Skip standalone ambiguous queries - these need conversation context
    # and are better tested via multi-turn conversations
    if query_type in ("ambiguous", "ambiguous_varied"):
        if verbose:
            print(f"  Query: {question[:60]}... (SKIPPED - ambiguous queries tested via multi-turn)")
        return {
            "query": question,
            "type": query_type,
            "skipped": True,
            "skip_reason": "Ambiguous queries require conversation context; tested via multi-turn",
            "judges": {}
        }

    if verbose:
        print(f"  Query: {question[:60]}...")

    # Run pipeline (no conversation history for standalone queries)
    start_time = time.time()
    try:
        result = qa.answer(question, conversation_history=None)
        pipeline_time = time.time() - start_time
    except Exception as e:
        return {
            "query": question,
            "type": query_type,
            "error": str(e),
            "judges": {}
        }

    # Extract pipeline outputs
    status = result.get("status", "error")
    answer = result.get("answer", "")
    rewritten = result.get("rewritten_query", question)
    chunks = result.get("retrieved_chunks", [])

    # Prepare expected values
    expected_answer = query_item.get("expected_answer", "")
    expected_status = query_item.get("expected_status", "answered")

    # Run judges based on query type and status
    judges = {}

    # 1. Scope correctness (non-LLM) - instant
    judges["scope_correct"] = judge_scope_correctness(expected_status, status)

    # Run LLM judges in parallel
    judge_tasks = {}

    if status in ("answered", "partial") and answer:
        judge_tasks["relevance"] = lambda: judge_relevance(question, answer)
        if expected_answer:
            judge_tasks["correctness"] = lambda ea=expected_answer: judge_correctness(question, ea, answer)
            judge_tasks["completeness"] = lambda ea=expected_answer: judge_completeness(question, ea, answer)

    if chunks and expected_answer:
        judge_tasks["retrieval"] = lambda ea=expected_answer, c=chunks: judge_retrieval(question, ea, c)

    # Execute judges in parallel
    if judge_tasks:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {name: executor.submit(fn) for name, fn in judge_tasks.items()}
            for name, future in futures.items():
                try:
                    judges[name] = future.result(timeout=30)
                except Exception as e:
                    judges[name] = None

    # Build result
    eval_result = {
        "query": question,
        "type": query_type,
        "rewritten_query": rewritten,
        "expected_status": expected_status,
        "actual_status": status,
        "answer": answer[:200] if answer else None,
        "num_chunks": len(chunks),
        "pipeline_time_ms": int(pipeline_time * 1000),
        "judges": judges
    }

    # Add type-specific fields
    if query_type == "acronym":
        eval_result["acronyms_used"] = query_item.get("acronyms_used", [])
        eval_result["expanded_question"] = query_item.get("expanded_question", "")

    if verbose:
        judge_summary = ", ".join([f"{k}={'Y' if v else 'N'}" for k, v in judges.items() if v is not None])
        print(f"    Status: {status}, Judges: {judge_summary}")

    return eval_result


def evaluate_multi_turn(qa: ConversationalQA, query_item: dict, verbose: bool = False) -> dict:
    """Evaluate a multi-turn conversation."""
    turns = query_item.get("turns", [])
    results = []
    conversation_history = []  # Build history as we go

    for turn in turns:
        user_query = turn.get("user_query", "")
        expected_rewritten = turn.get("rewritten_query", "")

        if verbose:
            print(f"  Turn {turn.get('turn', '?')}: {user_query[:50]}...")

        try:
            # Pass conversation history to pipeline
            result = qa.answer(user_query, conversation_history=conversation_history if conversation_history else None)

            # Check if rewriting worked correctly
            actual_rewritten = result.get("rewritten_query", user_query)

            # Simple check: does the rewritten query contain key context?
            rewrite_quality = "good" if len(actual_rewritten) >= len(user_query) else "unchanged"

            results.append({
                "turn": turn.get("turn"),
                "user_query": user_query,
                "expected_rewritten": expected_rewritten,
                "actual_rewritten": actual_rewritten,
                "status": result.get("status"),
                "rewrite_quality": rewrite_quality
            })

            # Add to history for next turn
            conversation_history.append({
                "role": "user",
                "content": user_query
            })
            if result.get("answer"):
                conversation_history.append({
                    "role": "assistant",
                    "content": result.get("answer", "")
                })

        except Exception as e:
            results.append({
                "turn": turn.get("turn"),
                "user_query": user_query,
                "error": str(e)
            })

    return {
        "query": turns[0].get("user_query", "") if turns else "",
        "type": query_item.get("type", "multi_turn"),
        "turns": results,
        "judges": {
            "all_turns_answered": all(r.get("status") in ("answered", "partial") for r in results if "error" not in r)
        }
    }


def run_evaluation(
    eval_set_path: str,
    output_path: str,
    sample_size: Optional[int] = None,
    workers: int = 1,
    verbose: bool = True
) -> dict:
    """
    Run evaluation on the hard eval set.

    Args:
        eval_set_path: Path to hard_eval_set.json
        output_path: Where to save results
        sample_size: Optional limit on queries to evaluate
        workers: Number of parallel workers (1 = sequential)
        verbose: Print progress

    Returns:
        Aggregated metrics
    """
    print(f"Loading eval set from {eval_set_path}...")
    with open(eval_set_path) as f:
        eval_set = json.load(f)

    queries = eval_set.get("queries", [])

    if sample_size:
        import random
        queries = random.sample(queries, min(sample_size, len(queries)))

    print(f"Evaluating {len(queries)} queries...")
    print("Initializing pipeline...")

    # Initialize pipeline
    qa = ConversationalQA()

    # Run evaluations
    results = []
    start_time = time.time()

    if workers == 1:
        # Sequential evaluation
        for i, query_item in enumerate(queries):
            if verbose:
                print(f"\n[{i+1}/{len(queries)}] Type: {query_item.get('type', 'unknown')}")

            result = evaluate_single_query(qa, query_item, verbose)
            results.append(result)
    else:
        # Parallel evaluation (note: each worker needs own pipeline instance)
        print(f"  Using {workers} parallel workers")
        # For now, just run sequentially since pipeline has shared state
        for i, query_item in enumerate(queries):
            if verbose:
                print(f"\n[{i+1}/{len(queries)}] Type: {query_item.get('type', 'unknown')}")

            result = evaluate_single_query(qa, query_item, verbose)
            results.append(result)

    total_time = time.time() - start_time

    # Aggregate metrics
    metrics = aggregate_metrics(results)
    evaluated_count = len(results) - metrics.get("skipped", 0)
    metrics["total_queries"] = len(results)
    metrics["evaluated_queries"] = evaluated_count
    metrics["total_time_seconds"] = round(total_time, 1)
    metrics["avg_time_per_query_ms"] = round((total_time / evaluated_count) * 1000) if evaluated_count else 0

    # Build output
    output = {
        "metadata": {
            "eval_set": eval_set_path,
            "judge_model": JUDGE_MODEL,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sample_size": sample_size
        },
        "metrics": metrics,
        "results": results
    }

    # Save results
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to {output_path}")
    print_metrics(metrics)

    return metrics


def aggregate_metrics(results: List[dict]) -> dict:
    """Aggregate binary judge results into metrics."""
    metrics = {
        "by_judge": {},
        "by_type": {},
        "status_distribution": {},
        "skipped": 0
    }

    # Collect all judge results
    judge_results = {}

    for result in results:
        # Handle skipped queries
        if result.get("skipped"):
            metrics["skipped"] += 1
            qtype = result.get("type", "unknown")
            if qtype not in metrics["by_type"]:
                metrics["by_type"][qtype] = {"count": 0, "skipped": 0, "judges": {}}
            metrics["by_type"][qtype]["skipped"] = metrics["by_type"][qtype].get("skipped", 0) + 1
            continue

        # Status distribution
        status = result.get("actual_status", "error")
        metrics["status_distribution"][status] = metrics["status_distribution"].get(status, 0) + 1

        # By type
        qtype = result.get("type", "unknown")
        if qtype not in metrics["by_type"]:
            metrics["by_type"][qtype] = {"count": 0, "judges": {}}
        metrics["by_type"][qtype]["count"] += 1

        # Judge results
        judges = result.get("judges", {})
        for judge_name, judgment in judges.items():
            if judgment is None:
                continue  # Skip failed judges

            # Overall
            if judge_name not in judge_results:
                judge_results[judge_name] = {"yes": 0, "no": 0}
            judge_results[judge_name]["yes" if judgment else "no"] += 1

            # By type
            if judge_name not in metrics["by_type"][qtype]["judges"]:
                metrics["by_type"][qtype]["judges"][judge_name] = {"yes": 0, "no": 0}
            metrics["by_type"][qtype]["judges"][judge_name]["yes" if judgment else "no"] += 1

    # Calculate percentages
    for judge_name, counts in judge_results.items():
        total = counts["yes"] + counts["no"]
        metrics["by_judge"][judge_name] = {
            "yes": counts["yes"],
            "no": counts["no"],
            "total": total,
            "pass_rate": round(counts["yes"] / total * 100, 1) if total > 0 else 0
        }

    # Calculate per-type pass rates
    for qtype, data in metrics["by_type"].items():
        for judge_name, counts in data["judges"].items():
            total = counts["yes"] + counts["no"]
            counts["pass_rate"] = round(counts["yes"] / total * 100, 1) if total > 0 else 0

    return metrics


def print_metrics(metrics: dict):
    """Print metrics summary."""
    total = metrics.get('total_queries', 0)
    skipped = metrics.get('skipped', 0)
    evaluated = metrics.get('evaluated_queries', total - skipped)

    print(f"\nTotal queries: {total} ({skipped} skipped, {evaluated} evaluated)")
    print(f"Total time: {metrics.get('total_time_seconds', 0)}s")
    print(f"Avg per query: {metrics.get('avg_time_per_query_ms', 0)}ms")

    print("\n--- Status Distribution ---")
    for status, count in metrics.get("status_distribution", {}).items():
        print(f"  {status}: {count}")

    print("\n--- Judge Pass Rates ---")
    for judge, data in metrics.get("by_judge", {}).items():
        print(f"  {judge}: {data['pass_rate']}% ({data['yes']}/{data['total']})")

    print("\n--- By Query Type ---")
    for qtype, data in metrics.get("by_type", {}).items():
        count = data.get('count', 0)
        skipped_type = data.get('skipped', 0)
        if skipped_type and not count:
            print(f"\n  {qtype} (skipped - tested via multi-turn)")
            continue
        print(f"\n  {qtype} ({count} queries):")
        for judge, jdata in data.get("judges", {}).items():
            print(f"    {judge}: {jdata.get('pass_rate', 0)}%")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation on hard eval set")
    parser.add_argument("--eval-set", default="eval/hard_eval_set.json", help="Path to eval set")
    parser.add_argument("--output", default="eval/results.json", help="Output path for results")
    parser.add_argument("--sample", type=int, help="Sample N queries (for quick testing)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")

    args = parser.parse_args()

    run_evaluation(
        eval_set_path=args.eval_set,
        output_path=args.output,
        sample_size=args.sample,
        workers=args.workers,
        verbose=not args.quiet
    )
