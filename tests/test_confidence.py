"""
Tests for Confidence Check module.

Run with: pytest tests/test_confidence.py -v
"""

import sys
sys.path.insert(0, "src")

from confidence import check_retrieval_confidence


class TestCheckRetrievalConfidence:
    """Tests for check_retrieval_confidence function."""

    def test_high_confidence(self):
        """High confidence: top score >= 7 AND 3+ chunks score >= 5."""
        results = [
            {"rerank_score": 9},
            {"rerank_score": 8},
            {"rerank_score": 7},
            {"rerank_score": 6},
            {"rerank_score": 5},
        ]
        output = check_retrieval_confidence(results)

        assert output["confident"] is True
        assert output["reason"] == "sufficient"
        assert output["top_score"] == 9.0
        assert output["num_relevant"] == 5  # all >= 5

    def test_low_confidence_weak_top(self):
        """Low confidence when top score is weak (< 5)."""
        results = [
            {"rerank_score": 4},
            {"rerank_score": 3},
            {"rerank_score": 3},
            {"rerank_score": 2},
            {"rerank_score": 1},
        ]
        output = check_retrieval_confidence(results)

        assert output["confident"] is False
        assert output["reason"] == "top_result_weak"
        assert output["top_score"] == 4.0
        assert output["num_relevant"] == 0

    def test_low_confidence_few_relevant(self):
        """Low confidence when top is good but few relevant chunks (< 3 with score >= 5)."""
        results = [
            {"rerank_score": 9},  # relevant
            {"rerank_score": 4},  # not relevant
            {"rerank_score": 3},
            {"rerank_score": 2},
            {"rerank_score": 1},
        ]
        output = check_retrieval_confidence(results)

        assert output["confident"] is False
        assert output["reason"] == "few_relevant_chunks"
        assert output["top_score"] == 9.0
        assert output["num_relevant"] == 1

    def test_empty_results(self):
        """Empty results should return low confidence."""
        results = []
        output = check_retrieval_confidence(results)

        assert output["confident"] is False
        assert output["reason"] == "no_results"
        assert output["top_score"] == 0.0
        assert output["num_relevant"] == 0

    def test_borderline_meets_threshold(self):
        """Borderline case that exactly meets the threshold."""
        results = [
            {"rerank_score": 7},  # exactly 7 (threshold)
            {"rerank_score": 5},  # relevant
            {"rerank_score": 5},  # relevant
            {"rerank_score": 4},  # not relevant
            {"rerank_score": 3},
        ]
        output = check_retrieval_confidence(results)

        assert output["confident"] is True  # exactly meets: top=7, relevant=3
        assert output["reason"] == "sufficient"
        assert output["top_score"] == 7.0
        assert output["num_relevant"] == 3

    def test_borderline_just_below_threshold(self):
        """Borderline case just below threshold (top=6, not 7)."""
        results = [
            {"rerank_score": 6},  # below 7 threshold
            {"rerank_score": 5},
            {"rerank_score": 5},
            {"rerank_score": 5},
            {"rerank_score": 5},
        ]
        output = check_retrieval_confidence(results)

        assert output["confident"] is False
        assert output["top_score"] == 6.0
        assert output["num_relevant"] == 5  # plenty relevant, but top not high enough

    def test_missing_rerank_score_defaults_to_zero(self):
        """Chunks without rerank_score should default to 0."""
        results = [
            {"rerank_score": 8},
            {"rerank_score": 6},
            {"other_field": "value"},  # no rerank_score
            {"rerank_score": 5},
        ]
        output = check_retrieval_confidence(results)

        assert output["top_score"] == 8.0
        assert output["num_relevant"] == 3  # 8, 6, 5 are >= 5

    def test_single_chunk_high_score(self):
        """Single chunk with high score - not confident (need 3+ relevant)."""
        results = [{"rerank_score": 10}]
        output = check_retrieval_confidence(results)

        assert output["confident"] is False
        assert output["reason"] == "few_relevant_chunks"
        assert output["top_score"] == 10.0
        assert output["num_relevant"] == 1

    def test_exactly_three_relevant(self):
        """Exactly 3 relevant chunks with good top score - confident."""
        results = [
            {"rerank_score": 8},
            {"rerank_score": 6},
            {"rerank_score": 5},
            {"rerank_score": 4},
            {"rerank_score": 3},
        ]
        output = check_retrieval_confidence(results)

        assert output["confident"] is True
        assert output["num_relevant"] == 3


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
