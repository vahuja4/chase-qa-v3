"""
LLM-Based Semantic Cache for V2 Pipeline

Uses LLM to match semantically equivalent queries, not just exact matches.
"""

import json
import os
import time
import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


CACHE_FILE = "data/query_cache.json"

CACHE_LOOKUP_PROMPT = """You are a query matcher for a financial Q&A cache.

Given a NEW query and a list of CACHED queries, determine if any cached query is semantically equivalent.

Two queries are equivalent if:
- They ask for the same information (even with different wording)
- The answer to one would fully answer the other
- Paraphrases, synonyms, or reordering don't change the meaning

NOT equivalent if:
- Different scope (one is broader/narrower)
- Different entities (different account types, different goals)
- One has additional constraints the other doesn't

Respond with JSON:
{
  "reasoning": "Brief analysis of the new query vs cached queries",
  "match_index": 0  // Index of matching cached query, or -1 if no match
}"""


def load_cache() -> list:
    """Load cache from file."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return []


def save_cache(cache: list):
    """Save cache to file."""
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f, indent=2)


def add_to_cache(query: str, response: dict):
    """Add a query-response pair to the cache."""
    cache = load_cache()

    # Don't cache failed responses
    if response.get("status") in ["out_of_scope", "insufficient_context"]:
        return

    cache.append({
        "query": query,
        "response": response,
        "timestamp": time.time()
    })

    # Keep cache size manageable (last 100 queries)
    if len(cache) > 100:
        cache = cache[-100:]

    save_cache(cache)


def llm_cache_lookup(query: str) -> dict:
    """
    Use LLM to find semantically equivalent cached query.

    Returns:
        {"hit": True, "response": {...}} on cache hit
        {"hit": False} on cache miss
    """
    cache = load_cache()

    if not cache:
        return {"hit": False}

    # Build list of cached queries for LLM
    cached_queries = "\n".join([
        f"[{i}] {entry['query']}"
        for i, entry in enumerate(cache)
    ])

    user_content = f"""NEW QUERY: {query}

CACHED QUERIES:
{cached_queries}

Is the new query semantically equivalent to any cached query?"""

    result = chat_completion(
        messages=[
            {"role": "system", "content": CACHE_LOOKUP_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=200,
        temperature=0
    )

    try:
        text = result.strip()

        # Extract JSON from response
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        parsed = json.loads(text)
        match_index = parsed.get("match_index", -1)

        if match_index >= 0 and match_index < len(cache):
            return {
                "hit": True,
                "response": cache[match_index]["response"],
                "matched_query": cache[match_index]["query"]
            }

        return {"hit": False}

    except:
        return {"hit": False}


def lookup_or_run_pipeline(query: str, pipeline_fn, conversation_history=None) -> dict:
    """
    Run cache lookup and pipeline in parallel.
    Return whichever provides a valid response first.

    Args:
        query: User's question
        pipeline_fn: Function that runs the full pipeline
        conversation_history: Optional conversation history

    Returns:
        Response dict (either from cache or pipeline)
    """
    from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait

    with ThreadPoolExecutor(max_workers=2) as executor:
        # Start both in parallel
        cache_future = executor.submit(llm_cache_lookup, query)
        pipeline_future = executor.submit(pipeline_fn, query, conversation_history)

        # Wait for first to complete
        done, pending = wait(
            [cache_future, pipeline_future],
            return_when=FIRST_COMPLETED
        )

        # Check if cache finished first and hit
        if cache_future in done:
            cache_result = cache_future.result()
            if cache_result["hit"]:
                response = cache_result["response"].copy()
                response["from_cache"] = True
                response["matched_query"] = cache_result.get("matched_query")
                # Don't wait for pipeline - just return
                return response

        # Cache miss or pipeline finished first - get pipeline result
        pipeline_result = pipeline_future.result()

        # Add successful result to cache
        add_to_cache(query, pipeline_result)

        pipeline_result["from_cache"] = False
        return pipeline_result


if __name__ == "__main__":
    # Test cache
    print("Testing LLM cache...")

    # Add a test entry
    test_response = {
        "status": "answered",
        "answer": "You typically need a credit score of 620+ for a conventional mortgage.",
        "sources": []
    }
    add_to_cache("What credit score do I need for a mortgage?", test_response)

    # Test lookup with paraphrase
    result = llm_cache_lookup("What's the minimum credit score to buy a house?")
    print(f"Lookup result: {result}")
