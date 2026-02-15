"""
LLM-based Listwise Reranker for V3 Pipeline

Uses a single LLM call to rank candidate documents by relevance.
Incorporates best practices from RankGPT, InsertRank, and REBEL:
- Letter identifiers (A-J) to avoid position bias
- Explicit relevance rubric to prevent topical-similarity over-indexing
- Retrieval scores injected into prompt (InsertRank)
- Permutation output format ([C] > [A] > [E]) for stability
- Sub-query context for multi-hop queries
"""

import re
import string

from llm_client import chat_completion

# Max chars per document to include in the prompt
MAX_DOC_CHARS = 1500

RERANK_SYSTEM = """You are a document relevance evaluator for a financial education Q&A system. Your task is to rank candidate documents by how well they ANSWER the user's specific question — not by topical similarity.

Relevance criteria (most to least important):
- HIGH: Contains specific information that directly answers the question with actionable details
- MEDIUM: Addresses the question with relevant details, even if not comprehensive
- LOW: Same general topic or category but does NOT answer the specific question asked
- IRRELEVANT: Different topic entirely

CRITICAL: A document about "credit scores" in general should NOT rank highly for a question about "buying a car with bad credit" unless it specifically covers that scenario. Topical overlap alone is NOT sufficient — the document must help answer the SPECIFIC question.

Output ONLY the ranking as letter identifiers from most to least relevant, e.g.:
[C] > [A] > [E] > [B] > [D] > [F]"""


def _letter(i: int) -> str:
    """Map index to letter identifier: 0→A, 1→B, etc."""
    return string.ascii_uppercase[i]


def _parse_permutation(text: str, n: int) -> list:
    """Parse '[C] > [A] > [E] > ...' into list of indices [2, 0, 4, ...]."""
    # Extract letters from [X] patterns
    letters = re.findall(r'\[([A-Z])\]', text)
    if not letters:
        # Fallback: try comma-separated or space-separated letters
        letters = re.findall(r'\b([A-Z])\b', text)

    indices = []
    seen = set()
    for ch in letters:
        idx = string.ascii_uppercase.index(ch)
        if idx < n and idx not in seen:
            indices.append(idx)
            seen.add(idx)

    # Append any missing indices at the end
    for i in range(n):
        if i not in seen:
            indices.append(i)

    return indices


def rerank_llm(query: str, documents: list, retrieval_scores: dict = None,
               top_k: int = 6, model: str = "ministral-14b") -> list:
    """
    Rerank documents using a single listwise LLM call.

    Args:
        query: User's question
        documents: List of dicts with doc_id, title, text
        retrieval_scores: Optional dict of doc_id → retrieval score
        top_k: Number of documents to return
        model: LLM model key

    Returns:
        List of (doc_dict, rank_position) tuples, ordered by relevance.
    """
    if not documents:
        return []
    if len(documents) == 1:
        return [(documents[0], 0)]

    # Build document entries with letter IDs
    doc_entries = []
    for i, doc in enumerate(documents):
        text = doc["text"][:MAX_DOC_CHARS]
        score_note = ""
        if retrieval_scores and doc["doc_id"] in retrieval_scores:
            score_note = f"  (retrieval score: {retrieval_scores[doc['doc_id']]:.3f})"
        doc_entries.append(f"[{_letter(i)}] {doc['title']}{score_note}\n{text}")

    docs_text = "\n\n---\n\n".join(doc_entries)

    user_msg = f"""Query: {query}

Candidate documents:

{docs_text}

Rank all {len(documents)} documents from MOST to LEAST relevant to answering the specific query above."""

    messages = [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": user_msg}
    ]

    response = chat_completion(messages, max_tokens=200, temperature=0, model=model)
    indices = _parse_permutation(response.strip(), len(documents))

    return [(documents[idx], rank) for rank, idx in enumerate(indices[:top_k])]


def rerank_llm_multi(query: str, sub_queries: list, documents: list,
                     doc_subquery_map: dict, retrieval_scores: dict = None,
                     top_k: int = 6, model: str = "ministral-14b") -> list:
    """
    Rerank documents using LLM with sub-query context for multi-hop.
    """
    if not documents:
        return []
    if len(documents) == 1:
        return [(documents[0], 0)]

    sq_text = "\n".join(f"  - {sq}" for sq in sub_queries)

    doc_entries = []
    for i, doc in enumerate(documents):
        text = doc["text"][:MAX_DOC_CHARS]
        sq = doc_subquery_map.get(doc["doc_id"], "")
        retrieval_note = f"  (retrieved for: \"{sq}\")" if sq else ""
        score_note = ""
        if retrieval_scores and doc["doc_id"] in retrieval_scores:
            score_note = f"  (retrieval score: {retrieval_scores[doc['doc_id']]:.3f})"
        doc_entries.append(f"[{_letter(i)}] {doc['title']}{retrieval_note}{score_note}\n{text}")

    docs_text = "\n\n---\n\n".join(doc_entries)

    user_msg = f"""Query: {query}

This query requires information from multiple topics. Sub-questions:
{sq_text}

A good answer needs documents that cover DIFFERENT sub-questions, not just one.

Candidate documents:

{docs_text}

Rank all {len(documents)} documents from MOST to LEAST relevant. Prefer documents that specifically answer a sub-question over documents that are merely topically related."""

    messages = [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": user_msg}
    ]

    response = chat_completion(messages, max_tokens=200, temperature=0, model=model)
    indices = _parse_permutation(response.strip(), len(documents))

    return [(documents[idx], rank) for rank, idx in enumerate(indices[:top_k])]
