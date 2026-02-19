"""
LLM-based Pointwise Reranker for V3 Pipeline

Scores each candidate document independently in parallel LLM calls.
All calls run concurrently via ThreadPoolExecutor for minimum latency.

Incorporates best practices from RankGPT and InsertRank:
- Explicit relevance rubric to prevent topical-similarity over-indexing
- Retrieval scores injected into prompt (InsertRank)
- Sub-query context for multi-hop queries
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_client import chat_completion

# Max chars per document to include in the prompt
MAX_DOC_CHARS = 1500

# Max parallel API calls (avoid rate limiting)
MAX_WORKERS = 10

# Minimum relevance score to keep a document (1-10 scale)
RELEVANCE_FLOOR = 5

RERANK_SYSTEM = """You are a document relevance evaluator for a financial education Q&A system.
Score the candidate document on how well it helps ANSWER the user's specific question.

Scoring rubric (1-10):
  9-10: PRIMARY — Directly and comprehensively answers the question with specific details
  7-8:  SUPPORTING — Contains information that meaningfully contributes to answering the question
  5-6:  PARTIAL — Has some relevant context but does not directly address the question
  3-4:  LOW — Same general topic or category but does NOT help answer the specific question
  1-2:  IRRELEVANT — Different topic entirely

CRITICAL: Topical overlap alone is NOT sufficient for a high score. A document about "credit scores" in general should score LOW (3-4) for a question about "buying a car with bad credit" unless it specifically covers that scenario.

Return ONLY valid JSON (no markdown fences):
{"score": 8, "reason": "brief explanation"}

Be precise — use the full 1-10 range."""


def _parse_single_score(text: str) -> tuple:
    """Parse a single score JSON from reranker response.

    Returns:
        (score, reason) tuple.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)

    parsed = json.loads(text)
    return (parsed.get("score", 0), parsed.get("reason", ""))


def _score_single(query: str, doc: dict, retrieval_score: float = None,
                  model: str = "claude-haiku", extra_context: str = "",
                  max_retries: int = 2) -> tuple:
    """Score a single document against the query with retry on failure.

    Returns:
        (score, reason) tuple.
    """
    import time as _time

    text = doc["text"]
    score_note = f"\nRetrieval score: {retrieval_score:.3f}" if retrieval_score is not None else ""

    user_msg = f"""Query: {query}
{extra_context}
Document: {doc['title']}{score_note}
{text}

Score this document on how well it helps answer the specific query above."""

    messages = [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": user_msg}
    ]

    for attempt in range(max_retries + 1):
        try:
            response = chat_completion(messages, max_tokens=200, temperature=0, model=model)
            return _parse_single_score(response.strip())
        except (json.JSONDecodeError, KeyError):
            return (5, "parse error")
        except Exception:
            if attempt < max_retries:
                _time.sleep(1.0 * (attempt + 1))  # backoff: 1s, 2s
            else:
                raise


def rerank_llm(query: str, documents: list, retrieval_scores: dict = None,
               top_k: int = 6, model: str = "ministral-14b",
               relevance_floor: int = RELEVANCE_FLOOR) -> tuple:
    """
    Rerank documents using parallel pointwise LLM calls.

    Each document is scored independently in a separate LLM call.
    All calls run concurrently for minimum latency.

    Args:
        query: User's question
        documents: List of dicts with doc_id, title, text
        retrieval_scores: Optional dict of doc_id -> retrieval score
        top_k: Maximum number of documents to return
        model: LLM model key
        relevance_floor: Minimum score to keep (1-10). Docs below this are cut.

    Returns:
        (ranked_docs, rerank_details):
        - ranked_docs: list of (doc_dict, rank_position) tuples, ordered by score
        - rerank_details: list of {"doc_id", "score", "reason"} for all scored docs
    """
    if not documents:
        return [], []
    if len(documents) == 1:
        return [(documents[0], 0)], [{"doc_id": documents[0]["doc_id"], "score": 10, "reason": "only candidate"}]

    # Score all documents in parallel
    scored = []
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(documents))) as executor:
        futures = {}
        for i, doc in enumerate(documents):
            lookup_key = doc.get("chunk_id", doc["doc_id"])
            rs = retrieval_scores.get(lookup_key) if retrieval_scores else None
            future = executor.submit(_score_single, query, doc, rs, model)
            futures[future] = i

        for future in as_completed(futures):
            idx = futures[future]
            try:
                score, reason = future.result()
            except Exception:
                score, reason = 0, "error"
            scored.append((idx, score, reason))

    # Sort by score descending, then by original index for ties
    scored.sort(key=lambda x: (-x[1], x[0]))

    # Build detail list for all scored docs
    rerank_details = []
    for idx, score, reason in scored:
        rerank_details.append({
            "doc_id": documents[idx]["doc_id"],
            "chunk_id": documents[idx].get("chunk_id"),
            "score": score,
            "reason": reason,
        })

    # Filter by relevance floor, enforce min 2 max top_k
    above_floor = [(idx, score, reason) for idx, score, reason in scored if score >= relevance_floor]
    if len(above_floor) < 2:
        # Keep at least the top 2 by score
        above_floor = scored[:2]
    above_floor = above_floor[:top_k]

    ranked = [(documents[idx], rank) for rank, (idx, score, reason) in enumerate(above_floor)]
    return ranked, rerank_details


def rerank_llm_multi(query: str, sub_queries: list, documents: list,
                     doc_subquery_map: dict, retrieval_scores: dict = None,
                     top_k: int = 6, model: str = "ministral-14b",
                     relevance_floor: int = RELEVANCE_FLOOR) -> tuple:
    """
    Rerank documents using parallel pointwise LLM calls with sub-query context.

    Each document is scored independently, with sub-query context included
    so the LLM understands the multi-hop nature of the query.

    Returns same tuple as rerank_llm: (ranked_docs, rerank_details).
    """
    if not documents:
        return [], []
    if len(documents) == 1:
        return [(documents[0], 0)], [{"doc_id": documents[0]["doc_id"], "score": 10, "reason": "only candidate"}]

    sq_text = "\n".join(f"  - {sq}" for sq in sub_queries)

    # Score all documents in parallel
    scored = []
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(documents))) as executor:
        futures = {}
        for i, doc in enumerate(documents):
            lookup_key = doc.get("chunk_id", doc["doc_id"])
            rs = retrieval_scores.get(lookup_key) if retrieval_scores else None
            # Look up sub-query by chunk_id first, then doc_id
            sq = doc_subquery_map.get(lookup_key, doc_subquery_map.get(doc["doc_id"], ""))
            extra = f"""
This query requires information from multiple topics. Sub-questions:
{sq_text}

Score highly if the document specifically answers one of the sub-questions. Score low if merely topically related."""
            if sq:
                extra += f'\nThis document was retrieved for: "{sq}"'

            future = executor.submit(_score_single, query, doc, rs, model, extra)
            futures[future] = i

        for future in as_completed(futures):
            idx = futures[future]
            try:
                score, reason = future.result()
            except Exception:
                score, reason = 0, "error"
            scored.append((idx, score, reason))

    scored.sort(key=lambda x: (-x[1], x[0]))

    rerank_details = []
    for idx, score, reason in scored:
        rerank_details.append({
            "doc_id": documents[idx]["doc_id"],
            "chunk_id": documents[idx].get("chunk_id"),
            "score": score,
            "reason": reason,
        })

    above_floor = [(idx, score, reason) for idx, score, reason in scored if score >= relevance_floor]
    if len(above_floor) < 2:
        above_floor = scored[:2]
    above_floor = above_floor[:top_k]

    ranked = [(documents[idx], rank) for rank, (idx, score, reason) in enumerate(above_floor)]
    return ranked, rerank_details
