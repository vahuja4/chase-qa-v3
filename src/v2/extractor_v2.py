"""
Sentence-Based Fact Extraction for V2 Pipeline

Instead of asking LLM to generate quotes, we:
1. Show sentences with IDs
2. LLM returns relevant sentence IDs
3. Code retrieves exact sentences

This is faster (smaller LLM output) and more accurate (guaranteed exact quotes).
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


EXTRACTION_PROMPT = """You are a sentence selector for Chase Bank's Q&A system.

IMPORTANT: All documents ARE Chase's official content. Any advice IS Chase's recommendation.

Given a query and numbered sentences, return IDs of sentences that help answer the query.

RULES:
- Select 1-8 relevant sentence IDs
- Return empty array if nothing relevant

Return JSON only:
{"ids": [3, 7, 12]}"""


def extract_sentences(query: str, doc: dict, model: str = None) -> dict:
    """
    Extract relevant sentences from a document using sentence IDs.

    Args:
        query: User's question
        doc: Document with 'doc_id', 'title', 'sentences' (list of {id, text})
        model: Optional model key to use

    Returns:
        {
            "doc_id": str,
            "title": str,
            "sentences": [{"id": int, "text": str}, ...]
        }
    """
    sentences = doc.get('sentences', [])
    if not sentences:
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "sentences": []
        }

    # Build sentence list for prompt
    sentence_list = "\n".join([
        f"[{s['id']}] {s['text']}"
        for s in sentences
    ])

    user_content = f"""Query: {query}

Document: {doc['title']}

Sentences:
{sentence_list}

Which sentences help answer the query? Return their IDs."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=100,  # Just need IDs array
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
        # Support both "ids" and "relevant_ids" keys
        relevant_ids = parsed.get("ids", parsed.get("relevant_ids", []))

        # Build sentence lookup
        sentence_map = {s['id']: s['text'] for s in sentences}

        # Retrieve actual sentences by ID
        retrieved = []
        for sid in relevant_ids:
            if sid in sentence_map:
                retrieved.append({
                    "id": sid,
                    "text": sentence_map[sid]
                })

        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "sentences": retrieved
        }
    except:
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "sentences": []
        }


def extract_sentences_parallel(query: str, documents: list, model: str = None) -> list:
    """
    Extract sentences from multiple documents in parallel.

    Args:
        query: User's question
        documents: List of documents with sentences
        model: Optional model key to use

    Returns:
        List of extraction results (one per document)
    """
    if not documents:
        return []

    with ThreadPoolExecutor(max_workers=len(documents)) as executor:
        futures = [
            executor.submit(extract_sentences, query, doc, model)
            for doc in documents
        ]
        results = [f.result() for f in futures]

    return results


def aggregate_sentences(extraction_results: list) -> dict:
    """
    Aggregate sentences from multiple documents.

    Returns:
        {
            "all_sentences": [{"text": ..., "doc_id": ..., "title": ...}, ...],
            "docs_with_sentences": int,
            "total_sentences": int
        }
    """
    all_sentences = []
    docs_with_sentences = 0

    for result in extraction_results:
        if result["sentences"]:
            docs_with_sentences += 1
            for sent in result["sentences"]:
                all_sentences.append({
                    "text": sent["text"],
                    "doc_id": result["doc_id"],
                    "title": result["title"]
                })

    return {
        "all_sentences": all_sentences,
        "docs_with_sentences": docs_with_sentences,
        "total_sentences": len(all_sentences)
    }


def load_documents_with_sentences(path: str = "data/documents_with_sentences.json") -> list:
    """Load documents with pre-computed sentences."""
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    import time

    # Load documents with sentences
    docs = load_documents_with_sentences()
    print(f"Loaded {len(docs)} documents with sentences")

    # Test query
    query = "What does Chase recommend I do with a bonus or raise?"

    # Filter to banking category for testing
    banking_docs = [d for d in docs if d["category"] == "banking"]
    print(f"Testing with {len(banking_docs)} banking docs")

    # Test single extraction
    test_doc = next(d for d in banking_docs if "budget" in d["title"].lower())
    print(f"\nTesting on: {test_doc['title']}")
    print(f"Total sentences: {len(test_doc['sentences'])}")

    t0 = time.time()
    result = extract_sentences(query, test_doc)
    elapsed = (time.time() - t0) * 1000

    print(f"\nExtracted {len(result['sentences'])} sentences in {elapsed:.0f}ms:")
    for sent in result["sentences"]:
        text = sent['text'][:100] + '...' if len(sent['text']) > 100 else sent['text']
        print(f"  [{sent['id']}] {text}")
