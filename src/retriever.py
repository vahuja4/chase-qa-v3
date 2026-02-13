"""
Hybrid Retriever for Chase Education Q&A

Combines semantic search (embeddings) with keyword search (BM25).
Supports LLM-powered category detection and reranking.
"""

import os
import json
import numpy as np
from typing import Optional

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from llm_utils import (
    check_scope,
    detect_categories,
    rerank_with_llm,
)
from query_rewriter import rewrite_query_if_needed


MODEL_NAME = "all-MiniLM-L6-v2"
QUIET = os.environ.get("RETRIEVER_QUIET", "").lower() in ("1", "true", "yes")

# Dynamic top-k based on category count
TOP_K_SINGLE_CATEGORY = 7    # 6-8 range
TOP_K_MULTI_CATEGORY = 11    # 10-12 range


def get_top_k(categories: list) -> int:
    """
    Determine chunk count based on category spread.

    Args:
        categories: List of detected categories

    Returns:
        7 for single category (6-8 range)
        11 for multi-category (10-12 range)
    """
    if not categories or len(categories) == 1:
        return TOP_K_SINGLE_CATEGORY
    else:
        return TOP_K_MULTI_CATEGORY


def log(msg: str):
    """Print if not in quiet mode."""
    if not QUIET:
        print(msg)


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer for BM25."""
    return text.lower().split()


class Retriever:
    """Hybrid retriever combining semantic and BM25 search."""

    def __init__(
        self,
        chunks_path: str = "data/chunks.json",
        embeddings_path: str = "data/embeddings.npy"
    ):
        log("Loading retriever...")

        # Load chunks
        with open(chunks_path) as f:
            self.chunks = json.load(f)
        log(f"  Loaded {len(self.chunks)} chunks")

        # Load embeddings
        self.embeddings = np.load(embeddings_path)
        log(f"  Loaded embeddings: {self.embeddings.shape}")

        # Verify alignment
        assert len(self.chunks) == self.embeddings.shape[0], \
            "Chunks and embeddings count mismatch!"

        # Build BM25 index
        log("  Building BM25 index...")
        tokenized_corpus = [tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Load embedding model
        log(f"  Loading embedding model: {MODEL_NAME}")
        self.model = SentenceTransformer(MODEL_NAME)

        log("Retriever ready.\n")

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Search using semantic similarity.

        Returns list of {"chunk": dict, "score": float}
        """
        # Encode query
        query_embedding = self.model.encode(query, normalize_embeddings=True)

        # Compute cosine similarity (dot product since embeddings are normalized)
        scores = np.dot(self.embeddings, query_embedding)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "chunk": self.chunks[idx],
                "score": float(scores[idx])
            })

        return results

    def bm25_search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Search using BM25 keyword matching.

        Returns list of {"chunk": dict, "score": float}
        """
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "chunk": self.chunks[idx],
                "score": float(scores[idx])
            })

        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        semantic_weight: float = 0.7,
        filters: Optional[dict] = None
    ) -> list[dict]:
        """
        Hybrid search combining semantic and BM25.

        Args:
            query: Search query
            top_k: Number of results to return
            semantic_weight: Weight for semantic scores (0-1), BM25 gets 1-semantic_weight
            filters: Optional dict of metadata filters, e.g. {"category": "credit-cards"}

        Returns:
            List of results with chunk, combined score, and individual scores
        """
        # Get all semantic scores
        query_embedding = self.model.encode(query, normalize_embeddings=True)
        semantic_scores = np.dot(self.embeddings, query_embedding)

        # Get all BM25 scores
        tokenized_query = tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Normalize BM25 scores to 0-1 range
        bm25_max = bm25_scores.max()
        if bm25_max > 0:
            bm25_normalized = bm25_scores / bm25_max
        else:
            bm25_normalized = bm25_scores

        # Combine scores
        combined_scores = (semantic_weight * semantic_scores) + \
                         ((1 - semantic_weight) * bm25_normalized)

        # Build results with all scores
        results = []
        for idx in range(len(self.chunks)):
            chunk = self.chunks[idx]

            # Apply filters
            if filters:
                skip = False
                for key, value in filters.items():
                    if chunk.get(key) != value:
                        skip = True
                        break
                if skip:
                    continue

            results.append({
                "chunk": chunk,
                "score": float(combined_scores[idx]),
                "semantic_score": float(semantic_scores[idx]),
                "bm25_score": float(bm25_scores[idx]),
            })

        # Sort by combined score and return top-k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def search_with_category_detection(
        self,
        query: str,
        top_k: int = 5,
        semantic_weight: float = 0.7
    ) -> dict:
        """
        Search with LLM-powered category detection and reranking.

        1. Detects relevant categories using LLM
        2. Retrieves from detected categories
        3. Reranks results using LLM

        Args:
            query: Search query
            top_k: Number of final results to return
            semantic_weight: Weight for semantic vs BM25 scores

        Returns:
            Dict with query, detected_categories, and results
        """
        # Step 1: Detect categories
        detected_categories = detect_categories(query)

        # Step 2: Retrieve based on number of categories
        if len(detected_categories) == 1:
            # Single category: retrieve more, then rerank
            raw_results = self.search(
                query,
                top_k=top_k * 2,
                semantic_weight=semantic_weight,
                filters={"category": detected_categories[0]}
            )
        else:
            # Multiple categories: retrieve from each, merge, then rerank
            all_results = []
            seen_chunk_ids = set()

            for category in detected_categories:
                category_results = self.search(
                    query,
                    top_k=top_k,
                    semantic_weight=semantic_weight,
                    filters={"category": category}
                )

                # Deduplicate by chunk_id
                for r in category_results:
                    chunk_id = r["chunk"]["chunk_id"]
                    if chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk_id)
                        all_results.append(r)

            raw_results = all_results

        # Step 3: Rerank with LLM
        reranked_results = rerank_with_llm(query, raw_results, top_k)

        return {
            "query": query,
            "detected_categories": detected_categories,
            "results": reranked_results
        }

    def search_conversational(
        self,
        query: str,
        conversation_history: Optional[list] = None,
        top_k: int = 5,
        semantic_weight: float = 0.7
    ) -> dict:
        """
        Search with scope checking, category detection, and retrieval sufficiency.

        This is the main entry point for conversational Q&A.

        Args:
            query: User's question
            conversation_history: Optional list of previous turns for query rewriting
            top_k: Number of final results to return
            semantic_weight: Weight for semantic vs BM25 scores

        Returns:
            dict with keys:
                - status: "success" | "out_of_scope" | "insufficient_context"
                - original_query: str
                - rewritten_query: str
                - query_was_rewritten: bool
                - detected_categories: list | None
                - results: list | None
                - refusal_reason: str | None
                - suggested_followup: str | None
        """
        original_query = query

        # Step 1: Rewrite query if conversation history exists (BEFORE scope check)
        rewrite_result = rewrite_query_if_needed(conversation_history, query)
        rewritten_query = rewrite_result["rewritten_query"]
        query_was_rewritten = rewrite_result["was_rewritten"]

        # Step 2: Check scope using rewritten query — if out of scope, return immediately
        scope_result = check_scope(rewritten_query)

        if not scope_result["in_scope"]:
            return {
                "status": "out_of_scope",
                "original_query": original_query,
                "rewritten_query": rewritten_query,
                "query_was_rewritten": query_was_rewritten,
                "detected_categories": None,
                "results": None,
                "refusal_reason": scope_result["reason"],
                "suggested_followup": scope_result["suggested_followup"]
            }

        # Step 3: Detect categories
        detected_categories = detect_categories(rewritten_query)

        # Step 4: Retrieve from relevant categories
        if len(detected_categories) == 1:
            raw_results = self.search(
                rewritten_query,
                top_k=top_k * 2,
                semantic_weight=semantic_weight,
                filters={"category": detected_categories[0]}
            )
        else:
            all_results = []
            seen_chunk_ids = set()

            for category in detected_categories:
                category_results = self.search(
                    rewritten_query,
                    top_k=top_k,
                    semantic_weight=semantic_weight,
                    filters={"category": category}
                )

                for r in category_results:
                    chunk_id = r["chunk"]["chunk_id"]
                    if chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk_id)
                        all_results.append(r)

            raw_results = all_results

        # Step 5: Rerank results
        reranked_results = rerank_with_llm(rewritten_query, raw_results, top_k)

        # Step 6: Return success
        return {
            "status": "success",
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "query_was_rewritten": query_was_rewritten,
            "detected_categories": detected_categories,
            "results": reranked_results,
            "refusal_reason": None,
            "suggested_followup": None
        }


def test_retriever():
    """Test the retriever with sample queries."""
    retriever = Retriever()

    test_queries = [
        ("What is a 580 credit score?", None),
        ("How do I open a checking account?", None),
        ("Tips for buying an electric vehicle", None),
    ]

    print("=" * 70)
    print("HYBRID SEARCH TESTS")
    print("=" * 70)

    for query, filters in test_queries:
        print(f"\nQuery: \"{query}\"")
        if filters:
            print(f"Filters: {filters}")
        print("-" * 70)

        results = retriever.search(query, top_k=3, filters=filters)

        for i, r in enumerate(results, 1):
            chunk = r["chunk"]
            print(f"\n  [{i}] {chunk['title']}")
            print(f"      Category: {chunk['category']} / {chunk['subcategory']}")
            print(f"      Scores: combined={r['score']:.3f} | semantic={r['semantic_score']:.3f} | bm25={r['bm25_score']:.1f}")
            print(f"      Text: {chunk['text'][:100]}...")

    # Test with category filter
    print("\n" + "=" * 70)
    print("FILTERED SEARCH TEST")
    print("=" * 70)

    query = "What is a good credit score?"
    filters = {"category": "credit-cards"}
    print(f"\nQuery: \"{query}\"")
    print(f"Filter: {filters}")
    print("-" * 70)

    results = retriever.search(query, top_k=5, filters=filters)

    all_match = True
    for i, r in enumerate(results, 1):
        chunk = r["chunk"]
        match = "✓" if chunk["category"] == "credit-cards" else "✗"
        if chunk["category"] != "credit-cards":
            all_match = False
        print(f"\n  [{i}] {match} {chunk['title']}")
        print(f"      Category: {chunk['category']} / {chunk['subcategory']}")
        print(f"      Score: {r['score']:.3f}")

    print(f"\n{'✓ All results match filter' if all_match else '✗ Some results do not match filter'}")


if __name__ == "__main__":
    test_retriever()
