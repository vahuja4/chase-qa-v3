"""
Confidence Check for Agentic RAG Pipeline

Analyzes reranker scores to determine if retrieval quality is sufficient.
Triggers agentic retry when confidence is low.
"""


def check_retrieval_confidence(reranked_results: list) -> dict:
    """
    Determine if retrieval quality is sufficient based on reranker scores.

    Args:
        reranked_results: List of chunks with 'rerank_score' field (0-10 scale)

    Returns:
        {
            "confident": bool,
            "reason": str,  # "sufficient", "no_results", "top_result_weak", "few_relevant_chunks"
            "top_score": float,
            "num_relevant": int  # chunks with score >= 5
        }

    Confidence criteria:
        High confidence: top_score >= 7 AND num_relevant >= 3
        Low confidence: otherwise
    """
    # Handle empty results
    if not reranked_results:
        return {
            "confident": False,
            "reason": "no_results",
            "top_score": 0.0,
            "num_relevant": 0
        }

    # Extract scores
    scores = [r.get("rerank_score", 0) for r in reranked_results]
    top_score = max(scores)
    num_relevant = sum(1 for s in scores if s >= 5)

    # Check confidence thresholds
    confident = top_score >= 7 and num_relevant >= 3

    # Determine reason
    if confident:
        reason = "sufficient"
    elif top_score < 5:
        reason = "top_result_weak"
    elif num_relevant < 3:
        reason = "few_relevant_chunks"
    else:
        reason = "borderline"

    return {
        "confident": confident,
        "reason": reason,
        "top_score": float(top_score),
        "num_relevant": num_relevant
    }


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CONFIDENCE CHECK - MANUAL TESTS")
    print("=" * 60)

    test_cases = [
        ("High confidence", [{"rerank_score": 9}, {"rerank_score": 8}, {"rerank_score": 7}, {"rerank_score": 6}, {"rerank_score": 5}]),
        ("Low - weak top", [{"rerank_score": 4}, {"rerank_score": 3}, {"rerank_score": 3}, {"rerank_score": 2}, {"rerank_score": 1}]),
        ("Low - few relevant", [{"rerank_score": 9}, {"rerank_score": 4}, {"rerank_score": 3}, {"rerank_score": 2}, {"rerank_score": 1}]),
        ("Empty results", []),
        ("Borderline (meets threshold)", [{"rerank_score": 7}, {"rerank_score": 5}, {"rerank_score": 5}, {"rerank_score": 4}, {"rerank_score": 3}]),
    ]

    for name, results in test_cases:
        output = check_retrieval_confidence(results)
        scores = [r.get("rerank_score", 0) for r in results]
        print(f"\n{name}")
        print(f"  Scores: {scores}")
        print(f"  Result: confident={output['confident']}, reason={output['reason']}")
        print(f"          top_score={output['top_score']}, num_relevant={output['num_relevant']}")
