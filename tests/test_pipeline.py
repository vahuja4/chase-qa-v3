"""
Tests for Pipeline module - specifically run_preprocessing_parallel function.

Run with: pytest tests/test_pipeline.py -v
"""

import sys
import os
import time

# Suppress LLM output during tests
os.environ["LLM_QUIET"] = "1"

sys.path.insert(0, "src")

from pipeline import run_preprocessing_parallel


class TestRunPreprocessingParallel:
    """Tests for run_preprocessing_parallel function."""

    def test_in_scope_query(self):
        """In-scope query should return categories."""
        result = run_preprocessing_parallel("What is a good credit score?")

        assert result["in_scope"] is True
        assert len(result["categories"]) > 0
        assert "credit-cards" in result["categories"]
        assert result["suggested_followup"] is None

    def test_out_of_scope_query(self):
        """Out-of-scope query should return empty categories."""
        result = run_preprocessing_parallel("Should I buy Tesla stock?")

        assert result["in_scope"] is False
        assert result["categories"] == []  # discarded
        assert result["scope_reason"] is not None

    def test_parallel_timing(self):
        """Both calls should complete faster than sequential."""
        # Time the parallel call
        start = time.time()
        result = run_preprocessing_parallel("What is APR on credit cards?")
        parallel_time = time.time() - start

        # Parallel should complete (we can't easily measure sequential without
        # restructuring, but we can verify it completes in reasonable time)
        assert parallel_time < 10  # Should be much faster than 10s
        assert result["in_scope"] is True
        print(f"\n  Parallel preprocessing time: {parallel_time:.2f}s")


def run_manual_tests():
    """Run tests manually without pytest."""
    print("=" * 60)
    print("RUN_PREPROCESSING_PARALLEL - MANUAL TESTS")
    print("=" * 60)

    # Test 1: In scope query - verify structure and categories
    print("\nTest 1: In-scope query (structure + categories)")
    print("  Query: 'What is a good credit score?'")
    start = time.time()
    result = run_preprocessing_parallel("What is a good credit score?")
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.2f}s")
    print(f"  in_scope: {result['in_scope']}")
    print(f"  categories: {result['categories']}")
    print(f"  scope_reason: {result['scope_reason']}")

    # Verify structure
    assert "in_scope" in result, "Missing in_scope field"
    assert "scope_reason" in result, "Missing scope_reason field"
    assert "categories" in result, "Missing categories field"
    assert "suggested_followup" in result, "Missing suggested_followup field"
    assert isinstance(result["categories"], list), "categories should be a list"
    print("  ✓ PASSED (structure valid)")

    # Test 2: Verify categories populated when in_scope
    print("\nTest 2: Categories populated when in_scope")
    print("  Query: 'How do I get a mortgage?'")
    start = time.time()
    result = run_preprocessing_parallel("How do I get a mortgage?")
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.2f}s")
    print(f"  in_scope: {result['in_scope']}")
    print(f"  categories: {result['categories']}")

    if result["in_scope"]:
        assert len(result["categories"]) > 0, "Expected categories when in_scope"
        print("  ✓ PASSED (categories populated)")
    else:
        assert result["categories"] == [], "Expected empty categories when out_of_scope"
        print("  ✓ PASSED (categories discarded for OOS)")

    # Test 3: Verify parallel execution timing
    print("\nTest 3: Parallel execution timing")
    print("  Query: 'What is APR vs APY?'")
    start = time.time()
    result = run_preprocessing_parallel("What is APR vs APY?")
    elapsed = time.time() - start
    print(f"  Time: {elapsed:.2f}s")
    print(f"  in_scope: {result['in_scope']}")
    print(f"  categories: {result['categories']}")

    # Parallel should be reasonably fast (< 10s for 2 LLM calls)
    assert elapsed < 10, f"Too slow: {elapsed}s"
    print("  ✓ PASSED (timing acceptable)")

    print("\n" + "=" * 40)
    print("All 3 tests passed! ✓")
    print("=" * 40)


if __name__ == "__main__":
    run_manual_tests()
