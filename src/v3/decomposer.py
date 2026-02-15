"""
Query Decomposer for V3 Pipeline

Breaks multi-hop queries into focused sub-queries so each can retrieve
independently. The cross-encoder then reranks the merged candidate pool
against the original query to filter noise.

Single-concept queries pass through unchanged.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


DECOMPOSE_PROMPT = """You are a query analyzer for a financial education Q&A system.

Given a user question, determine if it asks about MULTIPLE distinct financial concepts
that would be found in DIFFERENT documents. If so, break it into 2-3 focused sub-queries.

RULES:
1. Only decompose if the query clearly spans multiple topics (e.g., credit score AND mortgage,
   car loan AND house buying, savings AND debt payoff)
2. Each sub-query should target ONE specific concept that would match ONE document
3. Keep sub-queries natural and self-contained — each should work as a standalone search query
4. If the query is about a single topic, return it unchanged
5. Maximum 3 sub-queries
6. Do NOT add topics the user didn't ask about

Examples:

Query: "i got a car loan now want to buy house will that hurt me"
→ Multi-topic: car loan impact + mortgage requirements
{"needs_decomposition": true, "sub_queries": ["how does a car loan affect mortgage eligibility", "what credit score and DTI do I need for a mortgage"]}

Query: "should i save emergency fund or pay credit cards first"
→ Multi-topic: emergency fund + credit card debt + budgeting
{"needs_decomposition": true, "sub_queries": ["how much should I save in an emergency fund", "how does credit card debt affect credit score", "how to budget for savings and debt payoff"]}

Query: "what is PMI and how do i get rid of it"
→ Single topic: PMI (definition + removal are in the same document)
{"needs_decomposition": false, "sub_queries": ["what is PMI and how do i get rid of it"]}

Query: "whats the best time to buy a car"
→ Single topic: car buying timing
{"needs_decomposition": false, "sub_queries": ["whats the best time to buy a car"]}

Respond with JSON only."""


def decompose_query(query: str, model: str = None) -> dict:
    """
    Decompose a multi-hop query into focused sub-queries.

    Args:
        query: User's question
        model: Optional model key

    Returns:
        {
            "needs_decomposition": bool,
            "sub_queries": [str, ...],   # 1-3 sub-queries
            "original_query": str
        }
    """
    result = chat_completion(
        messages=[
            {"role": "system", "content": DECOMPOSE_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=300,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON — handle markdown fences
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Strip control characters
        text = re.sub(r'"[^"]*"', lambda m: re.sub(r'[\x00-\x1f]', ' ', m.group(0)), text)

        parsed = json.loads(text)
        needs_decomp = parsed.get("needs_decomposition", False)
        sub_queries = parsed.get("sub_queries", [query])

        # Validate sub-queries
        if not sub_queries or not isinstance(sub_queries, list):
            sub_queries = [query]
        # Cap at 3
        sub_queries = sub_queries[:3]

        return {
            "needs_decomposition": needs_decomp,
            "sub_queries": sub_queries,
            "original_query": query
        }
    except Exception:
        # Fallback: no decomposition
        return {
            "needs_decomposition": False,
            "sub_queries": [query],
            "original_query": query
        }
