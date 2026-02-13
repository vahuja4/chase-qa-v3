"""
Quote-Only Extraction for V2 Pipeline

Simplified approach:
- Extract only relevant quotes (exact substrings)
- No "fact" normalization (generator handles that)
- No quote_location (unnecessary)

Faster because LLM outputs less text.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


EXTRACTION_PROMPT = """You are a quote extractor for Chase Bank's Q&A system.

IMPORTANT: All documents ARE Chase's official educational content. Any advice IS Chase's recommendation.

Given a user query and a document, extract exact quotes that help answer the query.

RULES:
- Extract 1-3 most relevant quotes only
- Quotes MUST be EXACT substrings from the document (copy-paste only)
- Keep quotes concise (1-2 sentences each)
- Only extract quotes DIRECTLY relevant to the query
- If nothing relevant, return empty array

Return JSON only:
{"quotes": ["exact quote 1", "exact quote 2"]}"""


def extract_quotes(query: str, doc: dict, model: str = None) -> dict:
    """
    Extract relevant quotes from a document.

    Args:
        query: User's question
        doc: Document with 'doc_id', 'title', 'text'
        model: Optional model key to use

    Returns:
        {
            "doc_id": str,
            "title": str,
            "quotes": [str, ...]
        }
    """
    user_content = f"""Query: {query}

Document: {doc['title']}

{doc['text']}

Extract exact quotes that help answer the query."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=300,
        temperature=0,
        model=model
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
        quotes = parsed.get("quotes", [])

        # Validate quotes exist in document
        validated_quotes = []
        doc_text_lower = doc["text"].lower()
        for quote in quotes:
            if quote and (quote in doc["text"] or quote.lower() in doc_text_lower):
                validated_quotes.append(quote)
            elif quote:
                # Try partial match (first 50 chars)
                quote_start = quote[:50].lower()
                if quote_start in doc_text_lower:
                    validated_quotes.append(quote)

        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "quotes": validated_quotes
        }
    except:
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "quotes": []
        }


def extract_quotes_parallel(query: str, documents: list, model: str = None) -> list:
    """
    Extract quotes from multiple documents in parallel.
    """
    if not documents:
        return []

    with ThreadPoolExecutor(max_workers=len(documents)) as executor:
        futures = [
            executor.submit(extract_quotes, query, doc, model)
            for doc in documents
        ]
        results = [f.result() for f in futures]

    return results


def aggregate_quotes(extraction_results: list) -> dict:
    """
    Aggregate quotes from multiple documents.

    Returns format compatible with generator (fact-like structure):
        {
            "all_facts": [{"fact": quote, "quote": quote, "doc_id": ..., "title": ...}, ...],
            "docs_with_facts": int,
            "total_facts": int
        }
    """
    all_facts = []
    docs_with_facts = 0

    for result in extraction_results:
        if result["quotes"]:
            docs_with_facts += 1
            for quote in result["quotes"]:
                # Use quote as both fact and quote for compatibility
                all_facts.append({
                    "fact": quote,
                    "quote": quote,
                    "doc_id": result["doc_id"],
                    "title": result["title"]
                })

    return {
        "all_facts": all_facts,
        "docs_with_facts": docs_with_facts,
        "total_facts": len(all_facts)
    }


if __name__ == "__main__":
    import time
    from selector import load_documents

    docs = load_documents()
    query = "What does Chase recommend I do with a bonus or raise?"

    # Test on a relevant doc
    test_doc = next(d for d in docs if "cash management" in d["title"].lower())
    print(f"Testing on: {test_doc['title']}")

    t0 = time.time()
    result = extract_quotes(query, test_doc)
    elapsed = (time.time() - t0) * 1000

    print(f"\nExtracted {len(result['quotes'])} quotes in {elapsed:.0f}ms:")
    for i, quote in enumerate(result["quotes"]):
        print(f"  [{i}] {quote[:100]}...")
