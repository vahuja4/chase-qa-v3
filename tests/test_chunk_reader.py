"""
Tests for Chunk Reader module.

Run with: pytest tests/test_chunk_reader.py -v
"""

import sys
import os

# Suppress LLM output during tests
os.environ["LLM_QUIET"] = "1"

sys.path.insert(0, "src")

from chunk_reader import (
    read_chunk,
    read_chunks_parallel,
    aggregate_chunk_results,
    _parse_chunk_reader_response
)


class TestParseChunkReaderResponse:
    """Tests for JSON parsing helper."""

    def test_valid_json(self):
        """Valid JSON should parse correctly."""
        response = '{"relevance": "high", "facts": [{"fact": "test", "quote": "q"}], "missing": "none"}'
        result = _parse_chunk_reader_response(response)

        assert result["relevance"] == "high"
        assert len(result["facts"]) == 1
        assert result["facts"][0]["fact"] == "test"

    def test_markdown_fences(self):
        """Should strip markdown code fences."""
        response = '```json\n{"relevance": "medium", "facts": [], "missing": "info"}\n```'
        result = _parse_chunk_reader_response(response)

        assert result["relevance"] == "medium"
        assert result["missing"] == "info"

    def test_invalid_relevance(self):
        """Invalid relevance should default to 'low'."""
        response = '{"relevance": "super high", "facts": [], "missing": "x"}'
        result = _parse_chunk_reader_response(response)

        assert result["relevance"] == "low"

    def test_malformed_json(self):
        """Malformed JSON should return fallback."""
        response = 'This is not JSON at all'
        result = _parse_chunk_reader_response(response)

        assert result["relevance"] == "low"
        assert result["facts"] == []


class TestAggregateChunkResults:
    """Tests for result aggregation."""

    def test_aggregation(self):
        """Should correctly aggregate multiple chunk results."""
        results = [
            {
                "chunk_id": "c1",
                "relevance": "high",
                "facts": [{"fact": "f1", "quote": "q1"}],
                "missing": "need more"
            },
            {
                "chunk_id": "c2",
                "relevance": "low",
                "facts": [],
                "missing": "not relevant"
            },
            {
                "chunk_id": "c3",
                "relevance": "medium",
                "facts": [{"fact": "f2", "quote": "q2"}],
                "missing": "None - chunk fully addresses the query"
            }
        ]

        aggregated = aggregate_chunk_results(results)

        assert aggregated["high_relevance_chunks"] == ["c1"]
        assert aggregated["medium_relevance_chunks"] == ["c3"]
        assert aggregated["low_relevance_chunks"] == ["c2"]
        assert len(aggregated["all_facts"]) == 2
        # "None - chunk fully addresses the query" should be filtered out
        assert "need more" in aggregated["missing_info"]
        assert "not relevant" in aggregated["missing_info"]


def run_manual_tests():
    """Run tests manually with actual LLM calls."""
    print("=" * 60)
    print("CHUNK READER - MANUAL TESTS")
    print("=" * 60)

    # Test chunks
    relevant_chunk = {
        "chunk_id": "credit-001",
        "title": "Understanding Credit Scores",
        "text": "A credit score is a three-digit number that represents your creditworthiness. FICO scores range from 300 to 850. A score of 670 or above is generally considered good. Lenders use credit scores to determine loan approval and interest rates."
    }

    irrelevant_chunk = {
        "chunk_id": "auto-001",
        "title": "Buying Your First Car",
        "text": "When buying a car, consider factors like fuel efficiency, insurance costs, and maintenance. New cars depreciate quickly, losing up to 20% of value in the first year."
    }

    partial_chunk = {
        "chunk_id": "banking-001",
        "title": "APY Explained",
        "text": "APY (Annual Percentage Yield) represents the real rate of return on your savings, including compound interest. A higher APY means your money grows faster. APY is commonly used for savings accounts and CDs."
    }

    # Test 1: Relevant chunk
    print("\nTest 1: Relevant chunk")
    print("  Query: 'What is a good credit score?'")
    print("  Chunk: Understanding Credit Scores")
    result = read_chunk("What is a good credit score?", relevant_chunk)
    print(f"  Relevance: {result['relevance']}")
    print(f"  Facts count: {len(result['facts'])}")
    if result['facts']:
        print(f"  First fact: {result['facts'][0]['fact'][:60]}...")
    print(f"  Missing: {result['missing'][:60]}..." if len(result['missing']) > 60 else f"  Missing: {result['missing']}")

    assert result["relevance"] in ("high", "medium"), f"Expected high/medium relevance, got {result['relevance']}"
    print("  ✓ PASSED")

    # Test 2: Irrelevant chunk
    print("\nTest 2: Irrelevant chunk")
    print("  Query: 'What is a good credit score?'")
    print("  Chunk: Buying Your First Car")
    result = read_chunk("What is a good credit score?", irrelevant_chunk)
    print(f"  Relevance: {result['relevance']}")
    print(f"  Facts count: {len(result['facts'])}")

    assert result["relevance"] == "low", f"Expected low relevance, got {result['relevance']}"
    print("  ✓ PASSED")

    # Test 3: Structure validation
    print("\nTest 3: Response structure validation")
    print("  Query: 'What is APY?'")
    print("  Chunk: APY Explained")
    result = read_chunk("What is APY?", partial_chunk)
    print(f"  Relevance: {result['relevance']}")
    print(f"  Facts count: {len(result['facts'])}")
    print(f"  Missing: {result['missing'][:80]}..." if len(result['missing']) > 80 else f"  Missing: {result['missing']}")

    # Verify structure is correct
    assert "chunk_id" in result, "Missing chunk_id"
    assert "relevance" in result, "Missing relevance"
    assert "facts" in result, "Missing facts"
    assert "missing" in result, "Missing missing field"
    assert result["relevance"] in ("high", "medium", "low"), f"Invalid relevance: {result['relevance']}"
    assert isinstance(result["facts"], list), "facts should be a list"
    print("  ✓ PASSED (structure valid)")

    # Test 4: Parallel reading
    print("\nTest 4: Parallel chunk reading")
    all_chunks = [relevant_chunk, irrelevant_chunk, partial_chunk]
    print(f"  Reading {len(all_chunks)} chunks in parallel...")
    import time
    start = time.time()
    results = read_chunks_parallel("What is a good credit score?", all_chunks)
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.2f}s")
    print(f"  Results count: {len(results)}")

    # Aggregate
    aggregated = aggregate_chunk_results(results)
    print(f"  High relevance: {aggregated['high_relevance_chunks']}")
    print(f"  Low relevance: {aggregated['low_relevance_chunks']}")
    print(f"  Total facts: {len(aggregated['all_facts'])}")

    assert len(results) == 3, "Expected 3 results"
    print("  ✓ PASSED")

    print("\n" + "=" * 40)
    print("All 4 tests passed! ✓")
    print("=" * 40)


if __name__ == "__main__":
    # Run unit tests first (no LLM calls)
    print("=" * 60)
    print("UNIT TESTS (no LLM)")
    print("=" * 60)

    # Test parsing
    print("\nTest: JSON parsing...")
    response = '{"relevance": "high", "facts": [{"fact": "test", "quote": "q"}], "missing": "none"}'
    result = _parse_chunk_reader_response(response)
    assert result["relevance"] == "high"
    print("  ✓ Valid JSON parsing")

    response = '```json\n{"relevance": "medium", "facts": [], "missing": "info"}\n```'
    result = _parse_chunk_reader_response(response)
    assert result["relevance"] == "medium"
    print("  ✓ Markdown fence stripping")

    response = 'not json'
    result = _parse_chunk_reader_response(response)
    assert result["relevance"] == "low"
    print("  ✓ Malformed JSON fallback")

    # Test aggregation
    print("\nTest: Result aggregation...")
    results = [
        {"chunk_id": "c1", "relevance": "high", "facts": [{"fact": "f1", "quote": "q1"}], "missing": "x"},
        {"chunk_id": "c2", "relevance": "low", "facts": [], "missing": "y"},
    ]
    agg = aggregate_chunk_results(results)
    assert agg["high_relevance_chunks"] == ["c1"]
    assert agg["low_relevance_chunks"] == ["c2"]
    assert len(agg["all_facts"]) == 1
    print("  ✓ Aggregation works")

    print("\n" + "=" * 60)
    print("LLM TESTS (requires API)")
    print("=" * 60)

    run_manual_tests()
