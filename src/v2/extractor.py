"""
Fact Extraction for V2 Pipeline

Extracts facts with exact quotes from documents.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


EXTRACTION_PROMPT = """You are a fact extractor for a Q&A system.

Given a user query and a document, extract facts that help answer the query.

CRITICAL RULES:
- "quote" MUST be an EXACT verbatim substring from the document (copy-paste only)
- Only extract facts RELEVANT to the query
- If nothing relevant, return empty facts array
- Extract 1-5 facts maximum

Respond with JSON using these reasoning keys:
{
  "query_focus": "What specific information is this query seeking?",
  "relevant_sections": "Which parts of the document might contain answers?",
  "facts": [
    {
      "fact": "A clear, normalized statement of the information",
      "quote": "EXACT text from document - must be verbatim substring",
      "quote_location": "Beginning/middle/end of document where quote appears"
    }
  ]
}

If no relevant information exists, return:
{
  "query_focus": "...",
  "relevant_sections": "None found",
  "facts": []
}"""


def extract_facts(query: str, doc: dict, model: str = None) -> dict:
    """
    Extract facts from a single document.

    Args:
        query: User's question
        doc: Document with 'doc_id', 'title', 'text'
        model: Optional model key to use

    Returns:
        {
            "doc_id": str,
            "title": str,
            "facts": [{"fact": str, "quote": str}, ...]
        }
    """
    user_content = f"""Query: {query}

Document Title: {doc['title']}

Document Content:
{doc['text']}

Extract facts from this document that help answer the query. Remember: quotes must be EXACT substrings from the document."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=1000,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON from response - handle preamble text before code block
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Clean newlines inside JSON string values
        def clean_json_string(match):
            s = match.group(0)
            return s.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        parsed = json.loads(text)
        facts = parsed.get("facts", [])

        # Validate that quotes exist in document
        validated_facts = []
        for fact in facts:
            quote = fact.get("quote", "")
            # Check if quote is actually in the document (fuzzy - allow minor differences)
            if quote and (quote in doc["text"] or quote.lower() in doc["text"].lower()):
                validated_facts.append(fact)
            elif quote:
                # Try to find a close match (first 50 chars)
                quote_start = quote[:50].lower()
                if quote_start in doc["text"].lower():
                    validated_facts.append(fact)

        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "facts": validated_facts
        }
    except:
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "facts": []
        }


def extract_facts_parallel(query: str, documents: list, model: str = None) -> list:
    """
    Extract facts from multiple documents in parallel.

    Args:
        query: User's question
        documents: List of documents to process
        model: Optional model key to use

    Returns:
        List of extraction results (one per document)
    """
    if not documents:
        return []

    with ThreadPoolExecutor(max_workers=len(documents)) as executor:
        futures = [
            executor.submit(extract_facts, query, doc, model)
            for doc in documents
        ]
        results = [f.result() for f in futures]

    return results


def aggregate_facts(extraction_results: list) -> dict:
    """
    Aggregate facts from multiple documents.

    Returns:
        {
            "all_facts": [{"fact": ..., "quote": ..., "doc_id": ..., "title": ...}, ...],
            "docs_with_facts": int,
            "total_facts": int
        }
    """
    all_facts = []
    docs_with_facts = 0

    for result in extraction_results:
        if result["facts"]:
            docs_with_facts += 1
            for fact in result["facts"]:
                all_facts.append({
                    "fact": fact["fact"],
                    "quote": fact["quote"],
                    "doc_id": result["doc_id"],
                    "title": result["title"]
                })

    return {
        "all_facts": all_facts,
        "docs_with_facts": docs_with_facts,
        "total_facts": len(all_facts)
    }


if __name__ == "__main__":
    # Quick test
    from selector import load_documents

    docs = load_documents()
    query = "What credit score do I need for a mortgage?"

    # Find a mortgage doc
    mortgage_doc = next(d for d in docs if d["category"] == "mortgage")
    print(f"Testing extraction on: {mortgage_doc['title']}")

    result = extract_facts(query, mortgage_doc)
    print(f"\nExtracted {len(result['facts'])} facts:")
    for fact in result["facts"]:
        print(f"\n  Fact: {fact['fact']}")
        print(f"  Quote: {fact['quote'][:100]}...")
