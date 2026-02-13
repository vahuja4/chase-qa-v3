"""
Entity Extraction for Graph-RAG Prototype

One-time script to extract entities and relationships from all documents.
Run: python src/v2/graph_rag/extract_entities.py
"""

import json
import re
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from llm_client import chat_completion


EXTRACTION_PROMPT = """You are an entity extractor for a financial education knowledge graph.

Extract all notable entities and their relationships from this document.

ENTITY TYPES:
- concept: Financial concepts (e.g., "credit score", "APR", "50/30/20 rule")
- threshold: Numeric thresholds (e.g., "620 minimum credit score", "3.5% down payment")
- product: Financial products (e.g., "FHA loan", "CD", "money market account")
- action: Recommended actions (e.g., "automate savings", "pay bills on time")
- risk: Things to avoid (e.g., "lifestyle inflation", "missed payments")

RELATIONSHIP TYPES:
- requires: X requires Y (e.g., "conventional mortgage" requires "620 credit score")
- affects: X affects Y (e.g., "payment history" affects "credit score")
- prevents: X prevents Y (e.g., "automatic payments" prevents "missed payments")
- enables: X enables Y (e.g., "good credit" enables "lower interest rates")
- is_type_of: X is a type of Y (e.g., "FHA loan" is_type_of "mortgage")
- contrasts_with: X contrasts with Y (e.g., "needs" contrasts_with "wants")

RULES:
- Extract 5-15 entities per document
- Extract 3-10 relationships per document
- Entity names should be lowercase, normalized (e.g., "credit score" not "Credit Scores")
- Only extract relationships where BOTH entities are in your entity list

Return JSON only:
{
  "entities": [
    {"name": "credit score", "type": "concept", "description": "Three-digit number representing creditworthiness"}
  ],
  "relationships": [
    {"from": "payment history", "to": "credit score", "relation": "affects"}
  ]
}"""


def extract_entities_from_doc(doc: dict) -> dict:
    """Extract entities and relationships from a single document."""

    user_content = f"""Document: {doc['title']}
Category: {doc['category']}

Content:
{doc['text']}

Extract entities and relationships from this document."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=1500,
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

        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "entities": parsed.get("entities", []),
            "relationships": parsed.get("relationships", [])
        }
    except Exception as e:
        print(f"  Error parsing {doc['doc_id']}: {e}")
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "entities": [],
            "relationships": []
        }


def extract_all_entities(docs: list, max_workers: int = 5) -> list:
    """Extract entities from all documents in parallel."""

    results = []
    total = len(docs)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(extract_entities_from_doc, doc): doc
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

    # Entity name -> {type, description, doc_ids, mentions}
    entities = {}

    # List of all relationships with source doc
    relationships = []

    for result in extraction_results:
        doc_id = result["doc_id"]

        # Aggregate entities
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
            # Keep longest description
            if len(ent.get("description", "")) > len(entities[name]["description"]):
                entities[name]["description"] = ent["description"]

        # Collect relationships
        for rel in result["relationships"]:
            relationships.append({
                "from": rel["from"].lower().strip(),
                "to": rel["to"].lower().strip(),
                "relation": rel["relation"],
                "doc_id": doc_id
            })

    # Filter relationships to only include known entities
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
    import time

    # Load documents
    with open("data/documents_with_metadata.json") as f:
        docs = json.load(f)

    print(f"Extracting entities from {len(docs)} documents...")
    print("=" * 60)

    start = time.time()

    # Extract entities from all docs
    results = extract_all_entities(docs, max_workers=5)

    # Save raw extraction results
    with open("data/entity_extractions_raw.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw extractions to data/entity_extractions_raw.json")

    # Aggregate entities
    aggregated = aggregate_entities(results)

    # Save aggregated entities
    with open("data/entities.json", "w") as f:
        json.dump(aggregated, f, indent=2)

    elapsed = time.time() - start

    print(f"\n" + "=" * 60)
    print(f"Extraction complete in {elapsed:.1f}s")
    print(f"Total entities: {aggregated['stats']['total_entities']}")
    print(f"Total relationships: {aggregated['stats']['total_relationships']}")
    print(f"Filtered relationships: {aggregated['stats']['filtered_relationships']}")
    print(f"\nSaved to data/entities.json")

    # Show top entities by mention count
    print(f"\nTop 10 entities by mentions:")
    sorted_entities = sorted(aggregated["entities"], key=lambda x: x["mentions"], reverse=True)
    for ent in sorted_entities[:10]:
        print(f"  {ent['name']} ({ent['type']}): {ent['mentions']} mentions")
