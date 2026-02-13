"""
Build Knowledge Graph from Extracted Entities

Run after extract_entities.py to create the NetworkX graph.
Run: python src/v2/graph_rag/build_graph.py
"""

import json
import networkx as nx
from pathlib import Path


def build_knowledge_graph(entities_file: str = "data/entities.json") -> nx.DiGraph:
    """Build a directed graph from extracted entities and relationships."""

    with open(entities_file) as f:
        data = json.load(f)

    G = nx.DiGraph()

    # Add entity nodes with attributes
    for entity in data["entities"]:
        G.add_node(
            entity["name"],
            type=entity["type"],
            description=entity.get("description", ""),
            doc_ids=entity["doc_ids"],
            mentions=entity["mentions"]
        )

    # Add relationship edges
    for rel in data["relationships"]:
        # Edge from source to target with relationship type
        G.add_edge(
            rel["from"],
            rel["to"],
            relation=rel["relation"],
            doc_id=rel["doc_id"]
        )

    return G


def add_document_nodes(G: nx.DiGraph, docs_file: str = "data/documents_with_metadata.json"):
    """Add document nodes and link entities to their source documents."""

    with open(docs_file) as f:
        docs = json.load(f)

    doc_map = {d["doc_id"]: d for d in docs}

    # Add document nodes
    for doc in docs:
        G.add_node(
            f"doc:{doc['doc_id']}",
            type="document",
            title=doc["title"],
            category=doc["category"]
        )

    # Link entities to documents they appear in
    for node in list(G.nodes()):
        if node.startswith("doc:"):
            continue
        node_data = G.nodes[node]
        if "doc_ids" in node_data:
            for doc_id in node_data["doc_ids"]:
                G.add_edge(
                    node,
                    f"doc:{doc_id}",
                    relation="mentioned_in"
                )


def compute_entity_importance(G: nx.DiGraph) -> dict:
    """Compute importance scores for entities using PageRank."""

    # Filter to just entity nodes (not documents)
    entity_nodes = [n for n in G.nodes() if not str(n).startswith("doc:")]

    if not entity_nodes:
        return {}

    # Create subgraph of just entities
    entity_subgraph = G.subgraph(entity_nodes)

    # PageRank on entity relationships
    try:
        pagerank = nx.pagerank(entity_subgraph, alpha=0.85)
    except:
        # Fallback to degree centrality if PageRank fails
        pagerank = nx.degree_centrality(entity_subgraph)

    return pagerank


def save_graph(G: nx.DiGraph, output_file: str = "data/knowledge_graph.json"):
    """Save graph to JSON format for later loading."""

    data = {
        "nodes": [],
        "edges": []
    }

    for node, attrs in G.nodes(data=True):
        node_data = {"id": node, **attrs}
        # Convert lists to JSON-serializable format
        if "doc_ids" in node_data:
            node_data["doc_ids"] = list(node_data["doc_ids"])
        data["nodes"].append(node_data)

    for source, target, attrs in G.edges(data=True):
        data["edges"].append({
            "source": source,
            "target": target,
            **attrs
        })

    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)


def load_graph(input_file: str = "data/knowledge_graph.json") -> nx.DiGraph:
    """Load graph from JSON format."""

    with open(input_file) as f:
        data = json.load(f)

    G = nx.DiGraph()

    for node in data["nodes"]:
        node_id = node.pop("id")
        G.add_node(node_id, **node)

    for edge in data["edges"]:
        source = edge.pop("source")
        target = edge.pop("target")
        G.add_edge(source, target, **edge)

    return G


def print_graph_stats(G: nx.DiGraph):
    """Print statistics about the graph."""

    entity_nodes = [n for n in G.nodes() if not str(n).startswith("doc:")]
    doc_nodes = [n for n in G.nodes() if str(n).startswith("doc:")]

    # Count edges by type
    relation_counts = {}
    for _, _, attrs in G.edges(data=True):
        rel = attrs.get("relation", "unknown")
        relation_counts[rel] = relation_counts.get(rel, 0) + 1

    # Count entities by type
    type_counts = {}
    for node in entity_nodes:
        etype = G.nodes[node].get("type", "unknown")
        type_counts[etype] = type_counts.get(etype, 0) + 1

    print(f"Graph Statistics:")
    print(f"=" * 40)
    print(f"Total nodes: {G.number_of_nodes()}")
    print(f"  - Entity nodes: {len(entity_nodes)}")
    print(f"  - Document nodes: {len(doc_nodes)}")
    print(f"Total edges: {G.number_of_edges()}")
    print()
    print(f"Entity types:")
    for etype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  - {etype}: {count}")
    print()
    print(f"Relationship types:")
    for rel, count in sorted(relation_counts.items(), key=lambda x: -x[1]):
        print(f"  - {rel}: {count}")


if __name__ == "__main__":
    entities_file = "data/entities.json"

    if not Path(entities_file).exists():
        print(f"Error: {entities_file} not found.")
        print("Run extract_entities.py first to generate entity data.")
        exit(1)

    print("Building knowledge graph...")

    # Build graph from entities
    G = build_knowledge_graph(entities_file)
    print(f"Added {G.number_of_nodes()} entity nodes")

    # Add document nodes and entity-document links
    add_document_nodes(G)
    print(f"Added document nodes, total: {G.number_of_nodes()}")

    # Compute importance scores
    importance = compute_entity_importance(G)
    for node, score in importance.items():
        G.nodes[node]["importance"] = score

    # Save graph
    save_graph(G, "data/knowledge_graph.json")
    print(f"\nSaved to data/knowledge_graph.json")

    # Print stats
    print()
    print_graph_stats(G)

    # Show top entities by importance
    if importance:
        print(f"\nTop 10 entities by PageRank:")
        sorted_entities = sorted(importance.items(), key=lambda x: -x[1])
        for name, score in sorted_entities[:10]:
            etype = G.nodes[name].get("type", "?")
            print(f"  {name} ({etype}): {score:.4f}")
