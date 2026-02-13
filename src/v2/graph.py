"""
Content Graph Utilities for V2 Pipeline

Provides graph-based operations for:
- Retrieval expansion via link traversal
- Gap analysis (query → node mapping)
- Category connectivity checks
"""

import json
from collections import defaultdict
from pathlib import Path


class ContentGraph:
    """Content graph for document relationships."""

    def __init__(self, path: str = "data/content_graph.json"):
        with open(path) as f:
            data = json.load(f)

        self.nodes = data["nodes"]  # url -> {title, category, headings, tags}
        self.edges = data["edges"]  # [{source, target, type, weight}]

        # Build adjacency lists
        self._adjacency = defaultdict(list)  # url -> [(url, type, weight)]
        for e in self.edges:
            self._adjacency[e["source"]].append((e["target"], e["type"], e.get("weight", 1.0)))
            self._adjacency[e["target"]].append((e["source"], e["type"], e.get("weight", 1.0)))

        # Build URL lookups
        self._url_to_category = {url: n["category"] for url, n in self.nodes.items()}
        self._category_to_urls = defaultdict(set)
        for url, cat in self._url_to_category.items():
            self._category_to_urls[cat].add(url)

    def get_neighbors(self, url: str, edge_types: list = None, max_hops: int = 1) -> list:
        """
        Get neighboring documents via graph traversal.

        Args:
            url: Starting document URL
            edge_types: Filter by edge type (None = all)
            max_hops: Traversal depth (default 1)

        Returns:
            List of (url, total_weight) tuples, sorted by weight descending
        """
        if url not in self.nodes:
            return []

        visited = {url}
        frontier = [(url, 0)]  # (url, hop_count)
        neighbors = {}  # url -> max_weight

        while frontier:
            current_url, hops = frontier.pop(0)
            if hops >= max_hops:
                continue

            for neighbor_url, edge_type, weight in self._adjacency.get(current_url, []):
                if neighbor_url in visited:
                    continue
                if edge_types and edge_type not in edge_types:
                    continue

                visited.add(neighbor_url)
                # Decay weight by hop distance
                effective_weight = weight * (0.7 ** hops)
                neighbors[neighbor_url] = max(neighbors.get(neighbor_url, 0), effective_weight)
                frontier.append((neighbor_url, hops + 1))

        return sorted(neighbors.items(), key=lambda x: -x[1])

    def get_cross_category_neighbors(self, url: str) -> list:
        """Get neighbors from different categories."""
        if url not in self.nodes:
            return []

        source_cat = self._url_to_category.get(url)
        neighbors = self.get_neighbors(url, max_hops=1)

        return [
            (u, w) for u, w in neighbors
            if self._url_to_category.get(u) != source_cat
        ]

    def expand_categories(self, categories: list) -> list:
        """
        Expand category list based on graph connectivity.

        Returns categories that are well-connected to the input categories.
        """
        connected_cats = set(categories)

        for cat in categories:
            urls = self._category_to_urls.get(cat, set())
            for url in urls:
                for neighbor_url, edge_type, weight in self._adjacency.get(url, []):
                    if edge_type == "semantic_similarity" and weight > 0.6:
                        neighbor_cat = self._url_to_category.get(neighbor_url)
                        if neighbor_cat:
                            connected_cats.add(neighbor_cat)

        return list(connected_cats)

    def get_hub_documents(self, category: str = None, top_k: int = 5) -> list:
        """
        Get most connected documents (hubs).

        Args:
            category: Filter by category (None = all)
            top_k: Number of hubs to return

        Returns:
            List of (url, degree) tuples
        """
        degrees = defaultdict(int)
        for e in self.edges:
            if category:
                if self._url_to_category.get(e["source"]) != category:
                    continue
            degrees[e["source"]] += 1
            degrees[e["target"]] += 1

        if category:
            degrees = {u: d for u, d in degrees.items() if self._url_to_category.get(u) == category}

        return sorted(degrees.items(), key=lambda x: -x[1])[:top_k]

    def find_path(self, source_url: str, target_url: str, max_hops: int = 3) -> list:
        """
        Find shortest path between two documents.

        Returns list of URLs in path, or empty list if no path found.
        """
        if source_url not in self.nodes or target_url not in self.nodes:
            return []

        if source_url == target_url:
            return [source_url]

        visited = {source_url}
        queue = [(source_url, [source_url])]

        while queue:
            current, path = queue.pop(0)
            if len(path) > max_hops + 1:
                break

            for neighbor, _, _ in self._adjacency.get(current, []):
                if neighbor == target_url:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))

        return []

    def get_stats(self) -> dict:
        """Get graph statistics."""
        edge_types = defaultdict(int)
        for e in self.edges:
            edge_types[e["type"]] += 1

        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "edge_types": dict(edge_types),
            "categories": list(self._category_to_urls.keys()),
            "docs_per_category": {k: len(v) for k, v in self._category_to_urls.items()}
        }


# Singleton instance
_graph_instance = None


def get_content_graph() -> ContentGraph:
    """Get singleton ContentGraph instance."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = ContentGraph()
    return _graph_instance


if __name__ == "__main__":
    # Test
    graph = ContentGraph()
    stats = graph.get_stats()
    print("Graph Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Test neighbor lookup
    print("\nTest: Neighbors of 'Buying a car with bad credit'")
    url = "https://www.chase.com/personal/auto/education/buying/buying-a-car-with-bad-credit"
    neighbors = graph.get_neighbors(url)
    for n_url, weight in neighbors[:5]:
        title = graph.nodes.get(n_url, {}).get("title", "Unknown")
        print(f"  {weight:.2f}: {title[:50]}")

    # Test cross-category
    print("\nCross-category neighbors:")
    cross = graph.get_cross_category_neighbors(url)
    for n_url, weight in cross[:5]:
        title = graph.nodes.get(n_url, {}).get("title", "Unknown")
        cat = graph.nodes.get(n_url, {}).get("category", "?")
        print(f"  {weight:.2f} [{cat}]: {title[:40]}")
