"""
LLM Chunk Reader for Agentic RAG Pipeline

Reads chunks and extracts structured facts + identifies information gaps.
Used in the agentic retry path when retrieval confidence is low.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_client import chat_completion


CHUNK_READER_PROMPT = """You are a fact extractor. Given a user query and a document chunk, analyze the chunk and extract relevant information.

Your task:
1. RELEVANCE: How relevant is this chunk to answering the query? (high/medium/low)
   - high: Directly answers the query or contains key information needed
   - medium: Contains related information but doesn't fully answer
   - low: Not relevant to the query

2. FACTS: Extract specific facts from this chunk that help answer the query
   - Only include facts that are EXPLICITLY stated in the chunk
   - Include the exact quote from the chunk that supports each fact
   - If the chunk is not relevant, return an empty list

3. MISSING: What information would be needed to fully answer the query but is NOT in this chunk?
   - Be specific about what's missing
   - If the chunk fully answers the query, say "None - chunk fully addresses the query"

OUTPUT FORMAT — respond with ONLY valid JSON (no markdown fences):
{
    "relevance": "high" | "medium" | "low",
    "facts": [
        {"fact": "the extracted fact", "quote": "exact text from chunk"}
    ],
    "missing": "description of what information is not covered"
}"""


def read_chunk(query: str, chunk: dict) -> dict:
    """
    Extract facts and identify gaps in a single chunk.

    Args:
        query: User's question
        chunk: Dict with 'chunk_id', 'title', 'text'

    Returns:
        {
            "chunk_id": str,
            "relevance": "high" | "medium" | "low",
            "facts": [{"fact": str, "quote": str}],
            "missing": str
        }
    """
    chunk_id = chunk.get("chunk_id", "unknown")
    title = chunk.get("title", "Untitled")
    text = chunk.get("text", "")

    # Truncate very long chunks to avoid token limits
    if len(text) > 2000:
        text = text[:2000] + "..."

    user_prompt = f"""Query: {query}

Document Title: {title}

Document Content:
{text}

Extract facts relevant to the query and identify what's missing."""

    try:
        result = chat_completion(
            messages=[
                {"role": "system", "content": CHUNK_READER_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=400,
            temperature=0
        )

        # Parse JSON response
        parsed = _parse_chunk_reader_response(result)

        return {
            "chunk_id": chunk_id,
            "relevance": parsed.get("relevance", "low"),
            "facts": parsed.get("facts", []),
            "missing": parsed.get("missing", "Unable to determine")
        }

    except Exception as e:
        # Graceful fallback on any error
        return {
            "chunk_id": chunk_id,
            "relevance": "low",
            "facts": [],
            "missing": f"Error reading chunk: {str(e)}"
        }


def _parse_chunk_reader_response(response: str) -> dict:
    """Parse LLM response, handling markdown fences and malformed JSON."""
    text = response.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)

    # Try to extract JSON object
    json_match = re.search(r'\{[\s\S]*\}', text)
    if json_match:
        text = json_match.group()

    try:
        parsed = json.loads(text)

        # Validate relevance field
        if parsed.get("relevance") not in ("high", "medium", "low"):
            parsed["relevance"] = "low"

        # Validate facts is a list
        if not isinstance(parsed.get("facts"), list):
            parsed["facts"] = []

        # Validate each fact has required fields
        valid_facts = []
        for fact in parsed.get("facts", []):
            if isinstance(fact, dict) and "fact" in fact:
                valid_facts.append({
                    "fact": fact.get("fact", ""),
                    "quote": fact.get("quote", "")
                })
        parsed["facts"] = valid_facts

        # Ensure missing is a string (LLM sometimes returns dict)
        missing = parsed.get("missing", "")
        if not isinstance(missing, str):
            missing = str(missing) if missing else ""
        parsed["missing"] = missing

        return parsed

    except json.JSONDecodeError:
        return {
            "relevance": "low",
            "facts": [],
            "missing": "Failed to parse response"
        }


def read_chunks_parallel(query: str, chunks: list, max_workers: int = 5) -> list:
    """
    Read multiple chunks in parallel.

    Args:
        query: User's question
        chunks: List of chunk dicts
        max_workers: Maximum parallel LLM calls

    Returns:
        List of chunk reader results, in same order as input chunks
    """
    if not chunks:
        return []

    results = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_index = {
            executor.submit(read_chunk, query, chunk): i
            for i, chunk in enumerate(chunks)
        }

        # Collect results
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                results[index] = future.result()
            except Exception as e:
                # Fallback for any unexpected errors
                results[index] = {
                    "chunk_id": chunks[index].get("chunk_id", "unknown"),
                    "relevance": "low",
                    "facts": [],
                    "missing": f"Error: {str(e)}"
                }

    return results


def aggregate_chunk_results(chunk_results: list) -> dict:
    """
    Aggregate results from multiple chunk reads.

    Returns:
        {
            "all_facts": list of all facts with chunk_id,
            "high_relevance_chunks": list of chunk_ids,
            "medium_relevance_chunks": list of chunk_ids,
            "low_relevance_chunks": list of chunk_ids,
            "missing_info": list of unique missing info strings
        }
    """
    all_facts = []
    high_relevance = []
    medium_relevance = []
    low_relevance = []
    missing_info = set()

    for result in chunk_results:
        chunk_id = result.get("chunk_id", "unknown")
        relevance = result.get("relevance", "low")

        # Categorize by relevance
        if relevance == "high":
            high_relevance.append(chunk_id)
        elif relevance == "medium":
            medium_relevance.append(chunk_id)
        else:
            low_relevance.append(chunk_id)

        # Collect facts with chunk attribution
        for fact in result.get("facts", []):
            all_facts.append({
                "chunk_id": chunk_id,
                "fact": fact.get("fact", ""),
                "quote": fact.get("quote", "")
            })

        # Collect missing info (ensure it's a string)
        missing = result.get("missing", "")
        if not isinstance(missing, str):
            missing = str(missing) if missing else ""
        if missing and missing not in ("None - chunk fully addresses the query", ""):
            missing_info.add(missing)

    return {
        "all_facts": all_facts,
        "high_relevance_chunks": high_relevance,
        "medium_relevance_chunks": medium_relevance,
        "low_relevance_chunks": low_relevance,
        "missing_info": list(missing_info)
    }


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CHUNK READER - MANUAL TEST")
    print("=" * 60)

    # Sample chunks for testing
    test_chunks = [
        {
            "chunk_id": "credit-001",
            "title": "Understanding Credit Scores",
            "text": "A credit score is a three-digit number that represents your creditworthiness. FICO scores range from 300 to 850. A score of 670 or above is generally considered good. Lenders use credit scores to determine loan approval and interest rates."
        },
        {
            "chunk_id": "auto-001",
            "title": "Buying Your First Car",
            "text": "When buying a car, consider factors like fuel efficiency, insurance costs, and maintenance. New cars depreciate quickly, losing up to 20% of value in the first year. Used cars can be a more economical choice for budget-conscious buyers."
        }
    ]

    query = "What is a good credit score?"

    print(f"\nQuery: '{query}'")
    print("-" * 60)

    for chunk in test_chunks:
        print(f"\nReading chunk: {chunk['chunk_id']} - {chunk['title']}")
        result = read_chunk(query, chunk)
        print(f"  Relevance: {result['relevance']}")
        print(f"  Facts: {len(result['facts'])}")
        for fact in result['facts']:
            print(f"    - {fact['fact'][:60]}...")
        print(f"  Missing: {result['missing'][:60]}..." if len(result['missing']) > 60 else f"  Missing: {result['missing']}")

    print("\n" + "=" * 60)
    print("PARALLEL READ TEST")
    print("=" * 60)

    results = read_chunks_parallel(query, test_chunks)
    aggregated = aggregate_chunk_results(results)

    print(f"\nHigh relevance: {aggregated['high_relevance_chunks']}")
    print(f"Medium relevance: {aggregated['medium_relevance_chunks']}")
    print(f"Low relevance: {aggregated['low_relevance_chunks']}")
    print(f"Total facts extracted: {len(aggregated['all_facts'])}")
    print(f"Missing info items: {len(aggregated['missing_info'])}")
