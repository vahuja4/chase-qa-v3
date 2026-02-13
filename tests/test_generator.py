"""
Tests for Generator module - specifically enriched input support.

Run with: pytest tests/test_generator.py -v
"""

import sys
import os

# Suppress LLM output during tests
os.environ["LLM_QUIET"] = "1"

sys.path.insert(0, "src")

from generator import generate_response, generate_answer_with_citations


def run_manual_tests():
    """Run tests manually with actual LLM calls."""
    print("=" * 60)
    print("GENERATOR - ENRICHED INPUT TESTS")
    print("=" * 60)

    # Sample chunks (simulating reranked results)
    test_chunks = [
        {
            "chunk": {
                "chunk_id": "credit-001",
                "title": "Understanding Credit Scores",
                "text": "A credit score is a three-digit number that represents your creditworthiness. FICO scores range from 300 to 850. A score of 670 or above is generally considered good. Lenders use credit scores to determine loan approval and interest rates.",
                "url": "https://chase.com/credit-scores",
                "category": "credit-cards"
            },
            "rerank_score": 9
        },
        {
            "chunk": {
                "chunk_id": "credit-002",
                "title": "Building Credit",
                "text": "You can build credit by paying bills on time, keeping credit utilization low, and maintaining a mix of credit types. Payment history accounts for 35% of your FICO score. It typically takes 3-6 months of credit activity to generate a score.",
                "url": "https://chase.com/building-credit",
                "category": "credit-cards"
            },
            "rerank_score": 7
        }
    ]

    query = "What is a good credit score and how can I build credit?"

    # Test 1: Without enrichment (baseline)
    print("\nTest 1: Without enrichment (baseline)")
    print(f"  Query: '{query}'")
    result = generate_response(query, test_chunks, detected_categories=["credit-cards"])
    print(f"  Status: {result['status']}")
    print(f"  Answer length: {len(result['answer']) if result['answer'] else 0} chars")
    print(f"  Citations: {len(result['citations'])}")
    print(f"  used_enriched_context: {result['used_enriched_context']}")

    assert result["used_enriched_context"] == False, "Should not be enriched"
    assert "used_enriched_context" in result, "Missing used_enriched_context field"
    print("  ✓ PASSED")

    # Test 2: With extracted facts
    print("\nTest 2: With extracted facts")
    extracted_facts = [
        {"chunk_id": "credit-001", "fact": "FICO scores range from 300 to 850", "quote": "FICO scores range from 300 to 850"},
        {"chunk_id": "credit-001", "fact": "670 or above is considered good", "quote": "A score of 670 or above is generally considered good"},
        {"chunk_id": "credit-002", "fact": "Payment history is 35% of score", "quote": "Payment history accounts for 35% of your FICO score"},
    ]

    result = generate_response(
        query,
        test_chunks,
        detected_categories=["credit-cards"],
        extracted_facts=extracted_facts
    )
    print(f"  Status: {result['status']}")
    print(f"  Answer length: {len(result['answer']) if result['answer'] else 0} chars")
    print(f"  Citations: {len(result['citations'])}")
    print(f"  used_enriched_context: {result['used_enriched_context']}")

    assert result["used_enriched_context"] == True, "Should be enriched"
    print("  ✓ PASSED")

    # Test 3: With known gaps
    print("\nTest 3: With known gaps")
    known_gaps = ["No information about credit score monitoring services"]

    result = generate_response(
        query,
        test_chunks,
        detected_categories=["credit-cards"],
        extracted_facts=extracted_facts,
        known_gaps=known_gaps
    )
    print(f"  Status: {result['status']}")
    print(f"  used_enriched_context: {result['used_enriched_context']}")

    assert result["used_enriched_context"] == True
    print("  ✓ PASSED")

    # Test 4: Structure validation
    print("\nTest 4: Response structure validation")
    required_fields = [
        "status", "answer", "citations", "low_confidence_warnings",
        "sources_used", "refusal_reason", "suggested_followup", "used_enriched_context"
    ]
    missing = [f for f in required_fields if f not in result]
    if missing:
        print(f"  ✗ Missing fields: {missing}")
        assert False, f"Missing fields: {missing}"
    else:
        print(f"  All {len(required_fields)} required fields present")
        print("  ✓ PASSED")

    print("\n" + "=" * 40)
    print("All 4 tests passed! ✓")
    print("=" * 40)


def test_no_regression():
    """Test that existing functionality still works."""
    print("\n" + "=" * 60)
    print("REGRESSION TEST")
    print("=" * 60)

    # Simple query without enrichment
    test_chunks = [
        {
            "chunk": {
                "chunk_id": "test-001",
                "title": "Test Document",
                "text": "This is a test document about savings accounts. A savings account is a deposit account that earns interest. Most savings accounts offer around 0.5% to 5% APY.",
                "url": "https://example.com/test",
                "category": "banking"
            },
            "rerank_score": 8
        }
    ]

    result = generate_response(
        "What is a savings account?",
        test_chunks,
        detected_categories=["banking"]
    )

    print(f"  Status: {result['status']}")
    print(f"  Has answer: {result['answer'] is not None}")

    # Basic checks
    assert "status" in result
    assert "answer" in result
    assert "citations" in result
    assert result["used_enriched_context"] == False

    print("  ✓ No regression detected")


if __name__ == "__main__":
    test_no_regression()
    run_manual_tests()
