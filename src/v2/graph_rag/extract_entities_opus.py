"""
Entity Extraction using Claude Opus

One-time preprocessing script to extract entities and relationships from all documents.
Uses Claude for high-quality, reliable JSON output.

Run: python src/v2/graph_rag/extract_entities_opus.py
"""

import json
import os
import time
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
load_dotenv()

import anthropic


EXTRACTION_PROMPT = """You are an entity extractor for a financial education knowledge graph.

CONTEXT: We are building a Graph-RAG system for a Chase Bank Q&A chatbot. The corpus has 63 short educational articles covering credit cards, banking, mortgages, and auto loans.

The knowledge graph will be used at QUERY TIME like this:
1. User asks a question (e.g., "What credit score do I need for a mortgage?")
2. We extract entities from the query (e.g., "credit score", "mortgage")
3. We look up those entities in the graph and traverse relationships to find relevant documents
4. Those documents are then used to generate an answer

So the entities you extract need to be:
- DISCOVERABLE: Use common, normalized terms a user would naturally ask about
- CONNECTED: Capture relationships that link concepts across documents
- USEFUL FOR RETRIEVAL: If a user asks about entity X, traversing to related entities should lead to the right documents

ENTITY TYPES:
- concept: Financial concepts users ask about (e.g., "credit score", "apr", "50/30/20 rule", "debt-to-income ratio")
- threshold: Specific numeric values/requirements (e.g., "620 minimum credit score", "3.5% down payment", "20% down payment")
- product: Financial products (e.g., "fha loan", "conventional mortgage", "cd", "money market account", "checking account")
- action: Recommended actions (e.g., "automate savings", "pay bills on time", "check credit report")
- risk: Things to avoid or watch out for (e.g., "lifestyle inflation", "missed payments", "high utilization")

RELATIONSHIP TYPES:
- requires: X requires Y (e.g., "conventional mortgage" requires "620 credit score")
- affects: X affects Y (e.g., "payment history" affects "credit score")
- prevents: X prevents Y (e.g., "automatic payments" prevents "missed payments")
- enables: X enables Y (e.g., "good credit" enables "lower interest rates")
- is_type_of: X is a type of Y (e.g., "fha loan" is_type_of "mortgage")
- contrasts_with: X contrasts with Y (e.g., "needs" contrasts_with "wants")

RULES:
- Extract 5-15 entities per document
- Extract 3-10 relationships per document
- Entity names MUST be lowercase, normalized (e.g., "credit score" not "Credit Scores", "fha loan" not "FHA Loans")
- Only extract relationships where BOTH entities are in your entity list
- Prefer common terms users would search for over jargon
- Include the most important thresholds mentioned (specific numbers matter for user queries)

Return ONLY valid JSON, no markdown fences, no extra text:
{
  "entities": [
    {"name": "credit score", "type": "concept", "description": "Three-digit number representing creditworthiness"}
  ],
  "relationships": [
    {"from": "payment history", "to": "credit score", "relation": "affects"}
  ]
}"""


def extract_entities_from_doc(client: anthropic.Anthropic, doc: dict, model: str) -> dict:
    """Extract entities and relationships from a single document using Claude."""

    user_content = f"""Document: {doc['title']}
Category: {doc['category']}

Content:
{doc['text']}

Extract entities and relationships from this document."""

    try:
        response = client.messages.create(
            model=model,
            max_tokens=2000,
            temperature=0,
            system=EXTRACTION_PROMPT,
            messages=[{"role": "user", "content": user_content}]
        )

        text = response.content[0].text.strip()

        # Parse JSON - Claude should return clean JSON
        if text.startswith("```"):
            # Strip markdown fences if present
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])

        parsed = json.loads(text)

        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "entities": parsed.get("entities", []),
            "relationships": parsed.get("relationships", [])
        }
    except json.JSONDecodeError as e:
        print(f"  JSON error for {doc['doc_id']}: {e}")
        print(f"  Raw text: {text[:200]}...")
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "entities": [],
            "relationships": []
        }
    except Exception as e:
        print(f"  Error for {doc['doc_id']}: {e}")
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "entities": [],
            "relationships": []
        }


def extract_all_entities(docs: list, model: str, max_workers: int = 5) -> list:
    """Extract entities from all documents in parallel."""

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    results = []
    total = len(docs)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(extract_entities_from_doc, client, doc, model): doc
            for doc in docs
        }

        for i, future in enumerate(as_completed(futures)):
            doc = futures[future]
            try:
                result = future.result()
                results.append(result)
                entities = len(result["entities"])
                rels = len(result["relationships"])
                print(f"[{i+1}/{total}] {doc['doc_id']}: {entities} entities, {rels} relationships")
            except Exception as e:
                print(f"[{i+1}/{total}] {doc['doc_id']}: FAILED - {e}")

    return results


def aggregate_entities(extraction_results: list) -> dict:
    """Aggregate entities across all documents, tracking which docs mention each."""

    entities = {}
    relationships = []

    for result in extraction_results:
        doc_id = result["doc_id"]

        for ent in result["entities"]:
            name = ent["name"].lower().strip()
            if name not in entities:
                entities[name] = {
                    "name": name,
                    "type": ent.get("type", "concept"),
                    "description": ent.get("description", ""),
                    "doc_ids": [],
                    "mentions": 0
                }
            entities[name]["doc_ids"].append(doc_id)
            entities[name]["mentions"] += 1
            if len(ent.get("description", "")) > len(entities[name]["description"]):
                entities[name]["description"] = ent["description"]

        for rel in result["relationships"]:
            relationships.append({
                "from": rel["from"].lower().strip(),
                "to": rel["to"].lower().strip(),
                "relation": rel["relation"],
                "doc_id": doc_id
            })

    entity_names = set(entities.keys())
    valid_relationships = [
        rel for rel in relationships
        if rel["from"] in entity_names and rel["to"] in entity_names
    ]

    return {
        "entities": list(entities.values()),
        "relationships": valid_relationships,
        "stats": {
            "total_entities": len(entities),
            "total_relationships": len(valid_relationships),
            "filtered_relationships": len(relationships) - len(valid_relationships)
        }
    }


if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY not set")
        sys.exit(1)

    # Use Sonnet for cost efficiency (Opus would be ~10x more expensive)
    # Sonnet is more than capable for structured entity extraction
    MODEL = "claude-sonnet-4-20250514"

    with open("data/documents_with_metadata.json") as f:
        docs = json.load(f)

    print(f"Extracting entities from {len(docs)} documents using {MODEL}...")
    print("=" * 60)

    start = time.time()

    results = extract_all_entities(docs, model=MODEL, max_workers=5)

    # Save raw extractions
    with open("data/entity_extractions_raw.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw extractions to data/entity_extractions_raw.json")

    # Aggregate
    aggregated = aggregate_entities(results)

    with open("data/entities.json", "w") as f:
        json.dump(aggregated, f, indent=2)

    elapsed = time.time() - start

    # Stats
    failed = sum(1 for r in results if not r["entities"])
    print(f"\n{'=' * 60}")
    print(f"Extraction complete in {elapsed:.1f}s")
    print(f"Successful: {len(results) - failed}/{len(results)}")
    print(f"Failed: {failed}")
    print(f"Total entities: {aggregated['stats']['total_entities']}")
    print(f"Total relationships: {aggregated['stats']['total_relationships']}")
    print(f"Filtered relationships: {aggregated['stats']['filtered_relationships']}")
    print(f"\nSaved to data/entities.json")

    # Top entities
    print(f"\nTop 15 entities by mentions:")
    sorted_entities = sorted(aggregated["entities"], key=lambda x: x["mentions"], reverse=True)
    for ent in sorted_entities[:15]:
        print(f"  {ent['name']} ({ent['type']}): {ent['mentions']} mentions across {len(set(ent['doc_ids']))} docs")
