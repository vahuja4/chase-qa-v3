"""
Graph-Based Retrieval for Query-Time Document Selection

Uses entity extraction from query + graph traversal to find relevant documents.
Replaces LLM-based document selection with ~100ms graph operations.
"""

import json
import re
import sys
from pathlib import Path
from typing import List, Set, Tuple

import networkx as nx

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from llm_client import chat_completion

from build_graph import load_graph


def build_category_entity_catalogs(
    entities_file: str = "data/entities.json",
    docs_file: str = "data/documents_with_metadata.json"
) -> dict:
    """Build per-category entity catalogs for lean prompts."""

    with open(entities_file) as f:
        data = json.load(f)

    with open(docs_file) as f:
        docs = json.load(f)

    doc_categories = {d["doc_id"]: d["category"] for d in docs}

    # Group entities by category
    cat_entities = {}  # category -> set of entity names
    for e in data["entities"]:
        cats = set(doc_categories.get(did, "") for did in e["doc_ids"])
        for cat in cats:
            if cat:
                if cat not in cat_entities:
                    cat_entities[cat] = []
                cat_entities[cat].append(e["name"])

    # Build compact catalog string per category
    catalogs = {}
    for cat, names in cat_entities.items():
        catalogs[cat] = ", ".join(sorted(set(names)))

    return catalogs


QUERY_ENTITY_PROMPT_TEMPLATE = """Select 3-8 entities from the list below that best match the user's question.

These entities are nodes in a knowledge graph connected by relationships like:
requires, affects, prevents, enables, is_type_of, contrasts_with

Pick entities that directly relate to the question AND entities that would connect to useful documents.

AVAILABLE ENTITIES:
{catalog}

IMPORTANT: Only return entities that appear EXACTLY in the list above.

Return ONLY valid JSON, no other text:
{{"entities": ["entity1", "entity2"]}}"""


def extract_query_entities(query: str, entity_catalog: str) -> List[str]:
    """Extract entities from query by selecting from a category-filtered catalog."""

    prompt = QUERY_ENTITY_PROMPT_TEMPLATE.format(catalog=entity_catalog)

    result = chat_completion(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": query}
        ],
        max_tokens=200,
        temperature=0
    )

    try:
        text = result.strip()

        # Extract JSON
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1:
                text = text[start:end + 1]

        parsed = json.loads(text)
        entities = parsed.get("entities", [])
        return [e.lower().strip() for e in entities]
    except:
        return []


def fuzzy_match_entities(query_entities: List[str], graph_entities: Set[str]) -> List[str]:
    """Find graph entities that match query entities (exact or partial)."""

    matched = []

    for qe in query_entities:
        qe_lower = qe.lower()

        # Exact match
        if qe_lower in graph_entities:
            matched.append(qe_lower)
            continue

        # Partial match - query entity contained in graph entity or vice versa
        for ge in graph_entities:
            if qe_lower in ge or ge in qe_lower:
                matched.append(ge)

    return list(set(matched))


def keyword_fallback(query: str, graph_entities: Set[str], min_word_len: int = 3) -> List[str]:
    """
    Fallback when LLM entity extraction fails.
    Matches query words/phrases directly against graph entity names.
    """

    query_lower = query.lower()
    matched = []

    # Try matching full entity names against query text
    for ge in graph_entities:
        if ge in query_lower:
            matched.append(ge)

    if matched:
        return matched

    # If no full matches, try individual words from query against entity names
    # Split query into words, filter short/stop words
    stop_words = {
        "what", "how", "does", "the", "for", "and", "is", "it", "to", "do",
        "my", "i", "a", "an", "in", "of", "or", "can", "should", "between",
        "with", "from", "this", "that", "which", "when", "where", "why",
        "need", "get", "about", "than", "better", "best", "good", "bad",
        "difference", "work", "affect", "help", "much", "many"
    }

    query_words = [
        w.strip("?.,!") for w in query_lower.split()
        if len(w.strip("?.,!")) >= min_word_len and w.strip("?.,!") not in stop_words
    ]

    for word in query_words:
        for ge in graph_entities:
            # Word appears in entity name
            if word in ge.split():
                matched.append(ge)

    return list(set(matched))


def traverse_graph(
    G: nx.DiGraph,
    seed_entities: List[str],
    max_hops: int = 2,
    max_docs: int = 8
) -> Tuple[List[str], dict]:
    """
    Traverse graph from seed entities to find relevant documents.

    Returns:
        - List of doc_ids
        - Debug info dict
    """

    if not seed_entities:
        return [], {"error": "no_seed_entities"}

    visited_entities = set()
    relevant_docs = set()
    traversal_paths = []

    # BFS from seed entities
    frontier = [(e, 0) for e in seed_entities if e in G.nodes()]

    while frontier:
        entity, depth = frontier.pop(0)

        if entity in visited_entities:
            continue
        if depth > max_hops:
            continue

        visited_entities.add(entity)

        # Get documents this entity links to
        for neighbor in G.neighbors(entity):
            if str(neighbor).startswith("doc:"):
                doc_id = neighbor[4:]  # Remove "doc:" prefix
                relevant_docs.add(doc_id)
                traversal_paths.append({
                    "entity": entity,
                    "doc_id": doc_id,
                    "depth": depth
                })

            elif depth < max_hops and neighbor not in visited_entities:
                # Follow entity-to-entity relationships
                edge_data = G.get_edge_data(entity, neighbor)
                relation = edge_data.get("relation", "") if edge_data else ""

                # Don't follow "mentioned_in" edges to other entities
                if relation != "mentioned_in":
                    frontier.append((neighbor, depth + 1))
                    traversal_paths.append({
                        "from": entity,
                        "to": neighbor,
                        "relation": relation,
                        "depth": depth
                    })

    # Sort docs by how many paths lead to them
    doc_counts = {}
    for path in traversal_paths:
        if "doc_id" in path:
            doc_id = path["doc_id"]
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

    sorted_docs = sorted(doc_counts.keys(), key=lambda d: -doc_counts[d])

    return sorted_docs[:max_docs], {
        "seed_entities": seed_entities,
        "matched_entities": list(visited_entities),
        "traversal_paths": traversal_paths[:20],  # Limit for readability
        "doc_scores": doc_counts
    }


class GraphRetriever:
    """Graph-based document retriever."""

    def __init__(self, graph_file: str = "data/knowledge_graph.json",
                 entities_file: str = "data/entities.json",
                 docs_file: str = "data/documents_with_metadata.json"):
        self.G = load_graph(graph_file)
        self.entity_nodes = set(
            n for n in self.G.nodes()
            if not str(n).startswith("doc:")
        )
        self.category_catalogs = build_category_entity_catalogs(entities_file, docs_file)

    def _get_catalog_for_categories(self, categories: List[str]) -> str:
        """Build a combined catalog for the given categories."""
        all_entities = set()
        for cat in categories:
            if cat in self.category_catalogs:
                for name in self.category_catalogs[cat].split(", "):
                    all_entities.add(name.strip())
        return ", ".join(sorted(all_entities))

    def retrieve(
        self,
        query: str,
        categories: List[str] = None,
        max_hops: int = 2,
        max_docs: int = 6
    ) -> Tuple[List[str], dict]:
        """
        Retrieve relevant documents for a query.

        Steps:
        1. Use categories to filter entity catalog
        2. Extract entities from query using filtered catalog (LLM call ~1s)
        3. Match to graph entities (instant)
        4. Traverse graph (instant)
        5. Return doc_ids

        Args:
            query: User's question
            categories: Pre-detected categories from scope check (e.g., ["mortgage", "banking"])
            max_hops: Graph traversal depth
            max_docs: Maximum documents to return

        Returns:
            - List of doc_ids
            - Debug info
        """

        # Build catalog from detected categories (or all if none provided)
        if categories:
            catalog = self._get_catalog_for_categories(categories)
        else:
            catalog = self._get_catalog_for_categories(
                list(self.category_catalogs.keys())
            )

        # Extract entities from query using filtered catalog
        query_entities = extract_query_entities(query, catalog)

        # Match to graph
        matched = fuzzy_match_entities(query_entities, self.entity_nodes)
        used_fallback = False

        # Keyword fallback if LLM extraction or matching failed
        if not matched:
            matched = keyword_fallback(query, self.entity_nodes)
            used_fallback = True

        if not matched:
            return [], {
                "query_entities": query_entities,
                "matched_entities": [],
                "used_fallback": True,
                "error": "no_entity_matches"
            }

        # Traverse graph
        doc_ids, traversal_info = traverse_graph(
            self.G,
            matched,
            max_hops=max_hops,
            max_docs=max_docs
        )

        return doc_ids, {
            "query_entities": query_entities,
            "used_fallback": used_fallback,
            **traversal_info
        }


if __name__ == "__main__":
    import time

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from scope import check_scope_and_categories

    graph_file = "data/knowledge_graph.json"

    if not Path(graph_file).exists():
        print(f"Error: {graph_file} not found.")
        print("Run build_graph.py first.")
        exit(1)

    retriever = GraphRetriever(graph_file)
    print(f"Loaded graph with {len(retriever.entity_nodes)} entities")
    for k, v in retriever.category_catalogs.items():
        count = len(v.split(", "))
        print(f"  {k}: {count} entities")
    print()

    test_queries = [
        "What credit score do I need for a mortgage?",
        "How does the 50/30/20 rule work?",
        "Should I pay off debt or save for a house?",
        "What's the difference between FHA and conventional loans?",
        "How do late payments affect my credit?",
        "Is it better to buy a new or used car?",
        "Can bad credit affect my job search?",
        "What is PMI and how do I avoid it?",
    ]

    for query in test_queries:
        print(f"Query: {query}")
        start = time.time()

        # Step 1: Detect categories
        scope = check_scope_and_categories(query)
        categories = scope.get("categories", [])
        cat_time = time.time() - start

        # Step 2: Retrieve with category-filtered catalog
        doc_ids, debug = retriever.retrieve(query, categories=categories)

        elapsed = time.time() - start
        fallback = " (FALLBACK)" if debug.get("used_fallback") else ""
        print(f"  Categories: {categories} ({cat_time:.1f}s)")
        print(f"  Time: {elapsed:.2f}s{fallback}")
        print(f"  Query entities: {debug.get('query_entities', [])}")
        print(f"  Matched → graph: {debug.get('seed_entities', debug.get('matched_entities', []))[:8]}")
        print(f"  Documents ({len(doc_ids)}): {doc_ids}")
        print()
