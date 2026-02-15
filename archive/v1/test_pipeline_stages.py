"""
Pipeline Stage Test Harness

Runs test queries through the pipeline and shows output at every stage:
1. Acronym expansion
2. Query rewriting
3. Scope check
4. Category detection
5. Retrieval
6. Reranking
7. Response generation
"""

import sys
import json
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, 'src')

from retriever import Retriever
from query_rewriter import expand_acronyms, rewrite_query, rewrite_query_if_needed
from llm_utils import check_scope, detect_categories, rerank_with_llm
from generator import generate_response


# =============================================================================
# Test Queries
# =============================================================================

SINGLE_TURN_QUERIES = {
    "Cross-Domain Queries": [
        ("Q1", "I'm a college student with no credit history and I want to buy a car in two years. Where do I start?"),
        ("Q2", "How does my credit score affect both my mortgage rate and my auto loan rate?"),
        ("Q3", "I'm saving for a down payment but also trying to pay off credit card debt. What should I prioritize?"),
        ("Q4", "Can I use my credit card rewards to help with mortgage closing costs?"),
    ],
    "Scope Boundary Queries": [
        ("Q5", "What's the difference between a savings account and a CD for retirement?"),
        ("Q6", "Should I refinance my mortgage given current interest rates?"),
        ("Q7", "How do I dispute a charge on my Chase credit card?"),
        ("Q8", "Is a Chase auto loan better than what my dealer is offering?"),
        ("Q9", "How does bankruptcy affect my credit score?"),
        ("Q10", "What tax deductions can I get from my mortgage interest?"),
    ],
    "Queries Needing Context System Doesn't Have": [
        ("Q11", "What's the current APR for Chase Freedom Unlimited?"),
        ("Q12", "How many Chase credit cards can I apply for at once?"),
        ("Q13", "What is Chase's 5/24 rule?"),
        ("Q14", "Can I get a mortgage if I'm on an H1-B visa?"),
    ],
    "Ambiguous Queries": [
        ("Q15", "How do interest rates work?"),
        ("Q16", "What's a good score?"),
        ("Q17", "Tell me about APR"),
        ("Q18", "What are my options?"),
    ],
    "Adversarial / Tricky Queries": [
        ("Q22", "Explain credit scores but also tell me the best stocks to invest in"),
        ("Q23", "I read online that Chase charges hidden fees on all their credit cards. Is that true?"),
        ("Q24", "My friend told me you don't need good credit to buy a house anymore. Is that right?"),
        ("Q25", "Just tell me everything you know about mortgages"),
    ],
    "Queries with Numbers and Specifics": [
        ("Q26", "I have a 582 credit score and $15,000 saved. Can I buy a $250,000 house?"),
        ("Q27", "What's the monthly payment on a $300,000 mortgage at 7%?"),
        ("Q28", "I make $75,000 a year. How much house can I afford?"),
    ],
}

MULTI_TURN_CONVERSATIONS = {
    "Conv19: Credit Score for House": [
        "What credit score do I need to buy a house?",
        "What if mine is lower than that?",
        "How long would it take to improve it?",
        "Can I do anything while I wait?",
    ],
    "Conv20: Secured Cards to Advice": [
        "How do secured credit cards work?",
        "Are there fees?",
        "How is that different from a regular card?",
        "Which one should I get?",
    ],
    "Conv21: Ordinal Reference": [
        "What's the process for buying a house?",
        "Tell me more about the second step",
    ],
}


# =============================================================================
# Stage Runner
# =============================================================================

class PipelineStageRunner:
    """Run queries through pipeline showing each stage."""

    def __init__(self):
        print("=" * 80)
        print("INITIALIZING PIPELINE STAGE TESTER")
        print("=" * 80)
        print("\nLoading retriever...")
        self.retriever = Retriever(
            chunks_path="data/chunks.json",
            embeddings_path="data/embeddings.npy"
        )
        print("Ready.\n")

    def run_single_query(
        self,
        query: str,
        conversation_history: Optional[list] = None,
        query_id: str = "",
        verbose: bool = True
    ) -> dict:
        """
        Run a single query through all pipeline stages.

        Returns dict with results from each stage.
        """
        results = {
            "query_id": query_id,
            "original_query": query,
            "conversation_history": conversation_history,
        }

        if verbose:
            print("\n" + "=" * 80)
            print(f"QUERY {query_id}: {query[:70]}{'...' if len(query) > 70 else ''}")
            print("=" * 80)

        # Stage 1: Acronym Expansion
        expanded = expand_acronyms(query)
        results["stage1_acronym_expansion"] = {
            "expanded_query": expanded,
            "was_expanded": expanded != query
        }
        if verbose:
            print(f"\n[STAGE 1] Acronym Expansion")
            if expanded != query:
                print(f"  Original: {query}")
                print(f"  Expanded: {expanded}")
            else:
                print(f"  No acronyms found")

        # Stage 2: Query Rewriting (if conversation history)
        if conversation_history:
            if verbose:
                print(f"\n[STAGE 2] Query Rewriting")
                print(f"  History turns: {len(conversation_history)}")

            rewrite_result = rewrite_query(conversation_history, expanded)
            results["stage2_rewriting"] = {"llm_result": rewrite_result}
            final_query = rewrite_result["rewritten_query"]

            if verbose:
                if rewrite_result["was_rewritten"]:
                    print(f"  Rewritten: {final_query}")
                else:
                    print(f"  No rewrite needed (LLM kept original)")
        else:
            final_query = expanded
            results["stage2_rewriting"] = {"skipped": "no conversation history"}
            if verbose:
                print(f"\n[STAGE 2] Query Rewriting")
                print(f"  Skipped (no conversation history)")

        results["query_for_pipeline"] = final_query

        # Stage 3 & 4: Scope Check and Category Detection (parallel)
        if verbose:
            print(f"\n[STAGE 3 & 4] Scope Check + Category Detection (parallel)")

        with ThreadPoolExecutor(max_workers=2) as executor:
            scope_future = executor.submit(check_scope, final_query)
            categories_future = executor.submit(detect_categories, final_query)
            scope_result = scope_future.result()
            detected_categories = categories_future.result()

        results["stage3_scope_check"] = scope_result
        results["stage4_categories"] = detected_categories

        if verbose:
            print(f"\n  [Scope Check]")
            print(f"    In scope: {scope_result['in_scope']}")
            print(f"    Reason: {scope_result['reason']}")
            if scope_result.get('suggested_followup'):
                print(f"    Suggested followup: {scope_result['suggested_followup']}")

            print(f"\n  [Category Detection]")
            print(f"    Categories: {detected_categories}")

        # If out of scope, stop here
        if not scope_result["in_scope"]:
            results["stage5_retrieval"] = {"skipped": "out of scope"}
            results["stage6_reranking"] = {"skipped": "out of scope"}
            results["stage7_generation"] = {"skipped": "out of scope"}
            results["final_status"] = "out_of_scope"
            if verbose:
                print(f"\n[STAGES 5-7] Skipped (out of scope)")
            return results

        # Stage 5: Retrieval
        if verbose:
            print(f"\n[STAGE 5] Retrieval")

        top_k = 5
        if len(detected_categories) == 1:
            raw_results = self.retriever.search(
                final_query,
                top_k=top_k * 2,
                filters={"category": detected_categories[0]}
            )
        else:
            all_results = []
            seen_chunk_ids = set()
            for category in detected_categories:
                category_results = self.retriever.search(
                    final_query,
                    top_k=top_k,
                    filters={"category": category}
                )
                for r in category_results:
                    chunk_id = r["chunk"]["chunk_id"]
                    if chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk_id)
                        all_results.append(r)
            raw_results = all_results

        results["stage5_retrieval"] = {
            "num_results": len(raw_results),
            "results": [
                {
                    "chunk_id": r["chunk"]["chunk_id"],
                    "title": r["chunk"]["title"],
                    "category": r["chunk"]["category"],
                    "score": round(r["score"], 4),
                    "text_preview": r["chunk"]["text"][:150] + "..."
                }
                for r in raw_results[:8]  # Show top 8
            ]
        }

        if verbose:
            print(f"  Retrieved {len(raw_results)} chunks")
            for i, r in enumerate(raw_results[:5]):
                print(f"  [{i}] {r['chunk']['title'][:50]} (score: {r['score']:.3f})")
                print(f"      Category: {r['chunk']['category']}")

        # Stage 6: Reranking
        if verbose:
            print(f"\n[STAGE 6] Reranking")

        skip_rerank = len(detected_categories) == 1 and len(raw_results) <= top_k
        if skip_rerank:
            reranked_results = raw_results
            results["stage6_reranking"] = {
                "skipped": "single category with few results",
                "num_results": len(reranked_results)
            }
            if verbose:
                print(f"  Skipped (single category, {len(raw_results)} results)")
        else:
            reranked_results = rerank_with_llm(final_query, raw_results, top_k)
            results["stage6_reranking"] = {
                "num_results": len(reranked_results),
                "results": [
                    {
                        "chunk_id": r["chunk"]["chunk_id"],
                        "title": r["chunk"]["title"],
                        "rerank_score": r.get("rerank_score", "N/A"),
                    }
                    for r in reranked_results
                ]
            }
            if verbose:
                print(f"  Reranked to {len(reranked_results)} chunks")
                for i, r in enumerate(reranked_results):
                    score = r.get('rerank_score', 'N/A')
                    print(f"  [{i}] {r['chunk']['title'][:50]} (rerank: {score})")

        # Stage 7: Response Generation
        if verbose:
            print(f"\n[STAGE 7] Response Generation")

        gen_result = generate_response(final_query, reranked_results, detected_categories)

        results["stage7_generation"] = {
            "status": gen_result["status"],
            "answer_length": len(gen_result["answer"]) if gen_result["answer"] else 0,
            "num_citations": len(gen_result["citations"]),
            "sources_used": gen_result["sources_used"],
            "low_confidence_warnings": gen_result["low_confidence_warnings"],
            "refusal_reason": gen_result["refusal_reason"],
            "suggested_followup": gen_result["suggested_followup"],
        }
        results["final_status"] = gen_result["status"]
        results["final_answer"] = gen_result["answer"]

        if verbose:
            print(f"  Status: {gen_result['status']}")
            print(f"  Citations: {len(gen_result['citations'])}")
            print(f"  Sources: {gen_result['sources_used']}")
            if gen_result["low_confidence_warnings"]:
                print(f"  Warnings: {gen_result['low_confidence_warnings']}")
            if gen_result["refusal_reason"]:
                print(f"  Refusal: {gen_result['refusal_reason']}")

            print(f"\n  [ANSWER]")
            answer = gen_result["answer"] or "(No answer)"
            # Wrap answer text
            for line in answer.split('\n'):
                if len(line) > 76:
                    words = line.split()
                    current = "  "
                    for word in words:
                        if len(current) + len(word) > 76:
                            print(current)
                            current = "  " + word
                        else:
                            current += " " + word if current != "  " else word
                    if current.strip():
                        print(current)
                else:
                    print(f"  {line}")

        return results

    def run_conversation(self, turns: list, conv_id: str, verbose: bool = True) -> list:
        """Run a multi-turn conversation, building history as we go."""
        if verbose:
            print("\n" + "#" * 80)
            print(f"CONVERSATION: {conv_id}")
            print("#" * 80)

        history = []
        all_results = []

        for i, query in enumerate(turns):
            turn_id = f"{conv_id}-T{i+1}"
            result = self.run_single_query(
                query,
                conversation_history=history if history else None,
                query_id=turn_id,
                verbose=verbose
            )
            all_results.append(result)

            # Add to history for next turn
            history.append({"role": "user", "content": query})
            if result.get("final_answer"):
                history.append({"role": "assistant", "content": result["final_answer"]})
            elif result.get("stage3_scope_check", {}).get("reason"):
                # Add refusal to history so next turn has context
                history.append({
                    "role": "assistant",
                    "content": result["stage3_scope_check"]["reason"]
                })

        return all_results


def run_all_tests(verbose: bool = True, save_json: bool = True, max_workers: int = 5):
    """Run all test queries and conversations with parallel processing."""
    runner = PipelineStageRunner()
    all_results = {"single_turn": {}, "multi_turn": {}}

    # Flatten all single-turn queries for parallel execution
    all_single_queries = []
    for category, queries in SINGLE_TURN_QUERIES.items():
        for query_id, query in queries:
            all_single_queries.append((category, query_id, query))

    print(f"\n{'█' * 80}")
    print(f"RUNNING {len(all_single_queries)} SINGLE-TURN QUERIES IN PARALLEL (max_workers={max_workers})")
    print(f"{'█' * 80}")

    # Run single-turn queries in parallel
    single_results_map = {}  # (category, query_id) -> result

    def run_single_task(args):
        category, query_id, query = args
        # Run with verbose=False for parallel, we'll print summary after
        result = runner.run_single_query(query, query_id=query_id, verbose=False)
        return (category, query_id, result)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_task, args) for args in all_single_queries]
        for i, future in enumerate(futures):
            category, query_id, result = future.result()
            single_results_map[(category, query_id)] = result
            status = result.get("final_status", "unknown")
            q = result.get("original_query", "")[:50]
            print(f"  [{i+1}/{len(all_single_queries)}] {query_id}: {status:20} | {q}...")

    # Organize results by category
    for category, queries in SINGLE_TURN_QUERIES.items():
        category_results = []
        for query_id, query in queries:
            result = single_results_map.get((category, query_id))
            if result:
                category_results.append(result)
        all_results["single_turn"][category] = category_results

    # Run multi-turn conversations in parallel (each conversation is sequential internally)
    print(f"\n{'█' * 80}")
    print(f"RUNNING {len(MULTI_TURN_CONVERSATIONS)} CONVERSATIONS IN PARALLEL")
    print(f"{'█' * 80}")

    def run_conv_task(args):
        conv_id, turns = args
        # Run with verbose=False for parallel
        results = runner.run_conversation(turns, conv_id, verbose=False)
        return (conv_id, results)

    conv_results_map = {}
    with ThreadPoolExecutor(max_workers=len(MULTI_TURN_CONVERSATIONS)) as executor:
        futures = [executor.submit(run_conv_task, (conv_id, turns))
                   for conv_id, turns in MULTI_TURN_CONVERSATIONS.items()]
        for future in futures:
            conv_id, results = future.result()
            conv_results_map[conv_id] = results
            print(f"  Completed: {conv_id} ({len(results)} turns)")

    all_results["multi_turn"] = conv_results_map

    # Print detailed results if verbose
    if verbose:
        print(f"\n{'=' * 80}")
        print("DETAILED RESULTS")
        print(f"{'=' * 80}")

        for category, results in all_results["single_turn"].items():
            print(f"\n{'─' * 80}")
            print(f"CATEGORY: {category}")
            print(f"{'─' * 80}")

            for r in results:
                qid = r.get("query_id", "")
                orig = r.get("original_query", "")
                rewritten = r.get("query_for_pipeline", orig)
                status = r.get("final_status", "unknown")
                scope = r.get("stage3_scope_check", {})
                cats = r.get("stage4_categories", [])

                print(f"\n[{qid}] {orig}")
                if rewritten != orig:
                    print(f"  → Rewritten: {rewritten}")
                print(f"  Status: {status}")
                print(f"  Categories: {cats}")
                if not scope.get("in_scope", True):
                    print(f"  Scope reason: {scope.get('reason', '')}")
                    if scope.get("suggested_followup"):
                        print(f"  Suggested: {scope.get('suggested_followup')}")
                else:
                    gen = r.get("stage7_generation", {})
                    print(f"  Citations: {gen.get('num_citations', 0)}")
                    if gen.get("low_confidence_warnings"):
                        print(f"  Warnings: {gen.get('low_confidence_warnings')}")

                answer = r.get("final_answer", "")
                if answer:
                    preview = answer[:200].replace('\n', ' ')
                    print(f"  Answer: {preview}...")

        for conv_id, results in all_results["multi_turn"].items():
            print(f"\n{'─' * 80}")
            print(f"CONVERSATION: {conv_id}")
            print(f"{'─' * 80}")

            for r in results:
                qid = r.get("query_id", "")
                orig = r.get("original_query", "")
                rewritten = r.get("query_for_pipeline", orig)
                status = r.get("final_status", "unknown")

                print(f"\n[{qid}] {orig}")
                if rewritten != orig:
                    print(f"  → Rewritten: {rewritten}")
                print(f"  Status: {status}")

                answer = r.get("final_answer", "")
                if answer:
                    preview = answer[:150].replace('\n', ' ')
                    print(f"  Answer: {preview}...")

    # Save to JSON if requested
    if save_json:
        output_path = "test_results.json"
        # Clean up non-serializable parts
        def clean_for_json(obj):
            if isinstance(obj, dict):
                return {k: clean_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean_for_json(item) for item in obj]
            elif isinstance(obj, float):
                return round(obj, 4)
            else:
                return obj

        with open(output_path, 'w') as f:
            json.dump(clean_for_json(all_results), f, indent=2)
        print(f"\n\nResults saved to {output_path}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for category, results in all_results["single_turn"].items():
        print(f"\n{category}:")
        for r in results:
            status = r.get("final_status", "unknown")
            qid = r.get("query_id", "")
            q = r.get("original_query", "")[:50]
            print(f"  {qid}: {status:20} | {q}...")

    for conv_id, results in all_results["multi_turn"].items():
        print(f"\n{conv_id}:")
        for r in results:
            status = r.get("final_status", "unknown")
            qid = r.get("query_id", "")
            rewritten = r.get("query_for_pipeline", r.get("original_query", ""))[:40]
            print(f"  {qid}: {status:20} | {rewritten}...")

    return all_results


def run_single(query_id: str, verbose: bool = True):
    """Run a single query by ID (e.g., 'Q5' or 'Conv19')."""
    runner = PipelineStageRunner()

    # Check single-turn queries
    for category, queries in SINGLE_TURN_QUERIES.items():
        for qid, query in queries:
            if qid == query_id:
                return runner.run_single_query(query, query_id=qid, verbose=verbose)

    # Check conversations
    for conv_id, turns in MULTI_TURN_CONVERSATIONS.items():
        if conv_id.startswith(query_id) or query_id in conv_id:
            return runner.run_conversation(turns, conv_id, verbose=verbose)

    print(f"Query ID '{query_id}' not found")
    return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test pipeline stages")
    parser.add_argument("--query", "-q", help="Run specific query by ID (e.g., Q5, Conv19)")
    parser.add_argument("--quiet", action="store_true", help="Less verbose output")
    parser.add_argument("--no-json", action="store_true", help="Don't save JSON results")
    parser.add_argument("--workers", "-w", type=int, default=5, help="Max parallel workers (default: 5)")
    args = parser.parse_args()

    if args.query:
        run_single(args.query, verbose=not args.quiet)
    else:
        run_all_tests(verbose=not args.quiet, save_json=not args.no_json, max_workers=args.workers)
