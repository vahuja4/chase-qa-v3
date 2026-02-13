"""
Tests for Retriever module - specifically get_top_k function.

Run with: pytest tests/test_retriever.py -v
"""

import sys
sys.path.insert(0, "src")

from retriever import get_top_k, TOP_K_SINGLE_CATEGORY, TOP_K_MULTI_CATEGORY


class TestGetTopK:
    """Tests for get_top_k function."""

    def test_single_category(self):
        """Single category should return 7 (6-8 range)."""
        categories = ["mortgage"]
        result = get_top_k(categories)
        assert result == TOP_K_SINGLE_CATEGORY
        assert result == 7

    def test_two_categories(self):
        """Two categories should return 11 (10-12 range)."""
        categories = ["mortgage", "credit-cards"]
        result = get_top_k(categories)
        assert result == TOP_K_MULTI_CATEGORY
        assert result == 11

    def test_three_categories(self):
        """Three categories should return 11 (10-12 range)."""
        categories = ["mortgage", "credit-cards", "banking"]
        result = get_top_k(categories)
        assert result == TOP_K_MULTI_CATEGORY
        assert result == 11

    def test_empty_categories(self):
        """Empty categories should default to single category (7)."""
        categories = []
        result = get_top_k(categories)
        assert result == TOP_K_SINGLE_CATEGORY
        assert result == 7

    def test_four_categories(self):
        """Four categories (all) should return 11."""
        categories = ["mortgage", "credit-cards", "banking", "auto"]
        result = get_top_k(categories)
        assert result == TOP_K_MULTI_CATEGORY

    def test_none_categories(self):
        """None should default to single category (7)."""
        result = get_top_k(None)
        assert result == TOP_K_SINGLE_CATEGORY


if __name__ == "__main__":
    # Run tests manually
    print("=" * 60)
    print("GET_TOP_K - MANUAL TESTS")
    print("=" * 60)

    test_cases = [
        ("Single category", ["mortgage"], 7),
        ("Two categories", ["mortgage", "credit-cards"], 11),
        ("Three categories", ["mortgage", "credit-cards", "banking"], 11),
        ("Empty list", [], 7),
    ]

    all_passed = True
    for name, categories, expected in test_cases:
        result = get_top_k(categories)
        passed = result == expected
        status = "✓" if passed else "✗"
        print(f"{status} {name}: categories={categories} → top_k={result} (expected {expected})")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("=" * 40)
        print("All 4 tests passed! ✓")
        print("=" * 40)
    else:
        print("Some tests failed!")
