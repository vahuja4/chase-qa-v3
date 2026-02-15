"""
Full Conversational Q&A Pipeline for Chase Education

Orchestrates query rewriting, scope checking, retrieval, and response generation.
"""

from typing import Optional
from concurrent.futures import ThreadPoolExecutor

from retriever import Retriever, get_top_k
from query_rewriter import rewrite_query_if_needed
from llm_utils import check_scope, detect_categories, rerank_with_llm
from generator import generate_response
from confidence import check_retrieval_confidence
from chunk_reader import read_chunks_parallel, aggregate_chunk_results


DISCLAIMER = "This is educational information from Chase Bank, not personalized financial advice."


def run_preprocessing_parallel(query: str) -> dict:
    """
    Run scope check and category detection in parallel.

    Args:
        query: The (possibly rewritten) query to check

    Returns:
        {
            "in_scope": bool,
            "scope_reason": str,
            "categories": list,  # empty if out of scope
            "suggested_followup": str | None
        }
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        scope_future = executor.submit(check_scope, query)
        category_future = executor.submit(detect_categories, query)

        scope_result = scope_future.result()
        categories = category_future.result()

    # If out of scope, discard categories (wasted call, but faster overall)
    if not scope_result["in_scope"]:
        return {
            "in_scope": False,
            "scope_reason": scope_result["reason"],
            "categories": [],  # discarded
            "suggested_followup": scope_result.get("suggested_followup")
        }

    return {
        "in_scope": True,
        "scope_reason": scope_result["reason"],
        "categories": categories,
        "suggested_followup": None
    }


class ConversationalQA:
    """
    Full pipeline for conversational Q&A.

    Maintains no internal state — conversation history is passed in on each call.
    """

    def __init__(
        self,
        chunks_path: str = "data/chunks.json",
        embeddings_path: str = "data/embeddings.npy"
    ):
        """Initialize with retriever."""
        self.retriever = Retriever(
            chunks_path=chunks_path,
            embeddings_path=embeddings_path
        )

    def answer(
        self,
        query: str,
        conversation_history: Optional[list] = None,
        top_k: int = 5
    ) -> dict:
        """
        Process a query through the full pipeline.

        Args:
            query: User's question
            conversation_history: Optional list of previous turns
                [{"role": "user"|"assistant", "content": str}, ...]
            top_k: Number of chunks to retrieve

        Returns:
            Response dict matching the full schema
        """
        original_query = query

        # Step 1: Rewrite query if conversation history exists
        rewrite_result = rewrite_query_if_needed(conversation_history, query)
        rewritten_query = rewrite_result["rewritten_query"]
        query_was_rewritten = rewrite_result["was_rewritten"]

        # Step 2 & 3: Check scope and detect categories in parallel
        preprocess_result = run_preprocessing_parallel(rewritten_query)

        if not preprocess_result["in_scope"]:
            return self._build_response(
                status="out_of_scope",
                original_query=original_query,
                rewritten_query=rewritten_query,
                query_was_rewritten=query_was_rewritten,
                detected_categories=None,
                answer=None,
                citations=[],
                low_confidence_warnings=[],
                sources_used=[],
                refusal_reason=preprocess_result["scope_reason"],
                suggested_followup=preprocess_result["suggested_followup"]
            )

        # Extract categories from preprocessing result
        detected_categories = preprocess_result["categories"]

        # Step 4: Retrieve from relevant categories
        if len(detected_categories) == 1:
            raw_results = self.retriever.search(
                rewritten_query,
                top_k=top_k * 2,
                filters={"category": detected_categories[0]}
            )
        else:
            all_results = []
            seen_chunk_ids = set()

            for category in detected_categories:
                category_results = self.retriever.search(
                    rewritten_query,
                    top_k=top_k,
                    filters={"category": category}
                )

                for r in category_results:
                    chunk_id = r["chunk"]["chunk_id"]
                    if chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk_id)
                        all_results.append(r)

            raw_results = all_results

        # Step 5: Rerank results
        # Use dynamic top_k based on category count
        effective_top_k = get_top_k(detected_categories)

        # Always rerank to get scores for confidence check
        if raw_results:
            reranked_results = rerank_with_llm(rewritten_query, raw_results, effective_top_k)
        else:
            reranked_results = []

        # Step 6: Check retrieval confidence
        confidence_result = check_retrieval_confidence(reranked_results)
        agentic_path_used = False
        extracted_facts = None
        known_gaps = None

        # Step 7: If low confidence, run agentic path (chunk reader)
        if not confidence_result["confident"] and len(reranked_results) > 0:
            agentic_path_used = True

            # Read top chunks to extract facts and identify gaps
            chunks_to_read = [r["chunk"] for r in reranked_results[:5]]
            chunk_reader_results = read_chunks_parallel(rewritten_query, chunks_to_read)

            # Aggregate results
            aggregated = aggregate_chunk_results(chunk_reader_results)
            extracted_facts = aggregated["all_facts"]
            known_gaps = aggregated["missing_info"]

        # Step 8: Generate response with citations (enriched if agentic path)
        gen_result = generate_response(
            rewritten_query,
            reranked_results,
            detected_categories,
            extracted_facts=extracted_facts,
            known_gaps=known_gaps
        )

        # Steps 9-11 are handled inside generate_response

        # Step 12: Assemble final response
        return self._build_response(
            status=gen_result["status"],
            original_query=original_query,
            rewritten_query=rewritten_query,
            query_was_rewritten=query_was_rewritten,
            detected_categories=detected_categories,
            answer=gen_result["answer"],
            citations=gen_result["citations"],
            low_confidence_warnings=gen_result["low_confidence_warnings"],
            sources_used=gen_result["sources_used"],
            refusal_reason=gen_result["refusal_reason"],
            suggested_followup=gen_result["suggested_followup"],
            agentic_path_used=agentic_path_used,
            confidence_result=confidence_result
        )

    def _build_response(
        self,
        status: str,
        original_query: str,
        rewritten_query: str,
        query_was_rewritten: bool,
        detected_categories: list,
        answer: str,
        citations: list,
        low_confidence_warnings: list,
        sources_used: list,
        refusal_reason: str,
        suggested_followup: str,
        agentic_path_used: bool = False,
        confidence_result: dict = None
    ) -> dict:
        """Build the final response matching the schema."""
        response = {
            "status": status,
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "query_was_rewritten": query_was_rewritten,
            "detected_categories": detected_categories,
            "answer": answer,
            "citations": citations,
            "low_confidence_warnings": low_confidence_warnings,
            "sources_used": sources_used,
            "refusal_reason": refusal_reason,
            "suggested_followup": suggested_followup,
            "disclaimer": DISCLAIMER,
            "agentic_path_used": agentic_path_used
        }

        # Add confidence details if available
        if confidence_result:
            response["retrieval_confidence"] = {
                "confident": confidence_result["confident"],
                "reason": confidence_result["reason"],
                "top_score": confidence_result["top_score"],
                "num_relevant": confidence_result["num_relevant"]
            }

        return response


# =============================================================================
# Tests
# =============================================================================

def run_tests():
    """Run verification tests."""
    print("Initializing pipeline...")
    qa = ConversationalQA()

    print("\n" + "=" * 70)
    print("PIPELINE VERIFICATION TESTS")
    print("=" * 70)

    # Test 1: Fully answered
    print("\n### Test 1: Fully Answered ###")
    result = qa.answer("What is a 580 credit score?")
    print(f"Query: \"What is a 580 credit score?\"")
    print(f"Status: {result['status']}")
    if result['answer']:
        print(f"Answer: {result['answer'][:100]}...")
    print(f"Citations: {len(result['citations'])}")
    if result['citations']:
        print(f"  First citation claim: {result['citations'][0]['claim'][:50]}...")
    print(f"Sources: {len(result['sources_used'])}")

    # Test 3: Out of scope
    print("\n### Test 3: Out of Scope ###")
    result = qa.answer("Should I invest in index funds or individual stocks?")
    print(f"Query: \"Should I invest in index funds or individual stocks?\"")
    print(f"Status: {result['status']}")
    print(f"Answer is None: {result['answer'] is None}")
    print(f"Refusal reason: {result['refusal_reason']}")

    # Test 7: Conversation flow
    print("\n### Test 7: Conversation Flow ###")

    # Turn 1
    print("\nTurn 1:")
    r1 = qa.answer("What credit score do I need for a mortgage?")
    print(f"Query: \"What credit score do I need for a mortgage?\"")
    print(f"Status: {r1['status']}")

    # Turn 2
    print("\nTurn 2:")
    history = [
        {"role": "user", "content": "What credit score do I need for a mortgage?"},
        {"role": "assistant", "content": r1.get("answer") or "You typically need 620+..."}
    ]
    r2 = qa.answer("How can I improve it?", conversation_history=history)
    print(f"Query: \"How can I improve it?\"")
    print(f"Rewritten: \"{r2['rewritten_query']}\"")
    print(f"was_rewritten: {r2['query_was_rewritten']}")
    print(f"Status: {r2['status']}")

    # Turn 3
    print("\nTurn 3:")
    history.extend([
        {"role": "user", "content": "How can I improve it?"},
        {"role": "assistant", "content": r2.get("answer") or "You can improve your score..."}
    ])
    r3 = qa.answer("What about my taxes?", conversation_history=history)
    print(f"Query: \"What about my taxes?\"")
    print(f"Rewritten: \"{r3['rewritten_query']}\"")
    print(f"Status: {r3['status']}")
    if r3['refusal_reason']:
        print(f"Reason: {r3['refusal_reason']}")

    # Schema validation
    print("\n### Test 8: Schema Validation ###")
    required_fields = [
        "status", "original_query", "rewritten_query", "query_was_rewritten",
        "detected_categories", "answer", "citations", "low_confidence_warnings",
        "sources_used", "refusal_reason", "suggested_followup", "disclaimer"
    ]
    all_valid = True
    for field in required_fields:
        if field not in r1:
            print(f"✗ Missing field: {field}")
            all_valid = False
    if all_valid:
        print("✓ All required fields present")
    print(f"✓ Disclaimer present: {r1['disclaimer'] == DISCLAIMER}")

    print("\n" + "=" * 70)
    print("TESTS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
