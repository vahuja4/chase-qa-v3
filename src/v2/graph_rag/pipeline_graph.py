"""
Graph-RAG Pipeline Alternative

Uses graph traversal for document selection instead of LLM-based selection.
Expected improvement: ~8-12s faster (eliminates selection + extraction LLM calls)

This is a PROTOTYPE that doesn't affect the main pipeline.
"""

import json
import time
import sys
import importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def _import_module(module_name: str, file_path: str):
    """Import a module from a specific file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Get absolute paths
_v2_path = Path(__file__).parent.parent.resolve()
_src_path = Path(__file__).parent.parent.parent.resolve()

# Import v2 modules explicitly by path
scope = _import_module("scope", _v2_path / "scope.py")
extractor = _import_module("extractor", _v2_path / "extractor.py")
generator = _import_module("generator", _v2_path / "generator.py")
verifier = _import_module("verifier", _v2_path / "verifier.py")

# Import from src
sys.path.insert(0, str(_src_path))
from llm_client import chat_completion

# Import local module
sys.path.insert(0, str(Path(__file__).parent))
from graph_retriever import GraphRetriever

# Bind functions
check_scope_and_categories = scope.check_scope_and_categories
extract_facts = extractor.extract_facts
generate_answer = generator.generate_answer
verify_all_claims = verifier.verify_all_claims


def load_documents():
    """Load all documents."""
    with open("data/documents_with_metadata.json") as f:
        docs = json.load(f)
    return {d["doc_id"]: d for d in docs}


class GraphRAGPipeline:
    """
    Alternative pipeline using graph-based retrieval.

    Stages:
    1. Scope check (same as v2)
    2. Graph retrieval (replaces LLM document selection)
    3. Fact extraction (same as v2)
    4. Generation (same as v2)
    5. Verification (optional, same as v2)
    """

    def __init__(self, graph_file: str = "data/knowledge_graph.json"):
        self.retriever = GraphRetriever(graph_file)
        self.documents = load_documents()
        self.timings = {}

    def process_query(
        self,
        query: str,
        skip_verification: bool = False,
        use_quotes_only: bool = False,
        max_docs: int = 6
    ) -> dict:
        """Process a query through the graph-RAG pipeline."""

        self.timings = {}
        total_start = time.time()

        # Stage 1: Scope check
        stage_start = time.time()
        scope_result = check_scope_and_categories(query)
        self.timings["scope"] = time.time() - stage_start

        if not scope_result["in_scope"]:
            return {
                "status": "out_of_scope",
                "reason": scope_result["reason"],
                "suggested_followup": scope_result.get("suggested_followup"),
                "timings": self.timings
            }

        # Stage 2: Graph retrieval (replaces LLM selection)
        stage_start = time.time()
        doc_ids, retrieval_debug = self.retriever.retrieve(
            query,
            categories=scope_result.get("categories", []),
            max_hops=2,
            max_docs=max_docs
        )
        self.timings["graph_retrieval"] = time.time() - stage_start

        if not doc_ids:
            return {
                "status": "no_documents",
                "reason": "Graph traversal found no relevant documents",
                "retrieval_debug": retrieval_debug,
                "timings": self.timings
            }

        # Get full documents
        selected_docs = [self.documents[did] for did in doc_ids if did in self.documents]

        # Stage 3: Fact extraction (parallel)
        stage_start = time.time()
        all_facts = []

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(extract_facts, query, doc): doc
                for doc in selected_docs
            }

            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result and result.get("facts"):
                        all_facts.extend([
                            {**f, "doc_id": result["doc_id"], "title": result["title"]}
                            for f in result["facts"]
                        ])
                except Exception as e:
                    pass

        self.timings["extraction"] = time.time() - stage_start

        if not all_facts:
            return {
                "status": "insufficient_context",
                "reason": "No relevant facts extracted from documents",
                "selected_docs": [d["doc_id"] for d in selected_docs],
                "timings": self.timings
            }

        # Limit facts
        all_facts = all_facts[:15]

        # Stage 4: Generation
        stage_start = time.time()
        generation_result = generate_answer(query, all_facts)
        self.timings["generation"] = time.time() - stage_start

        # Stage 5: Verification (optional)
        verification_results = {}
        if not skip_verification and generation_result.get("claims"):
            stage_start = time.time()
            verification_results = verify_all_claims(
                generation_result["claims"],
                all_facts
            )
            self.timings["verification"] = time.time() - stage_start

        self.timings["total"] = time.time() - total_start

        return {
            "status": "success",
            "answer": generation_result.get("answer", ""),
            "claims": generation_result.get("claims", []),
            "inferences": generation_result.get("inferences", []),
            "gaps": generation_result.get("gaps", []),
            "facts": all_facts,
            "selected_docs": [d["doc_id"] for d in selected_docs],
            "verification": verification_results,
            "retrieval_debug": retrieval_debug,
            "timings": self.timings
        }


def compare_pipelines(query: str):
    """Compare graph-RAG vs standard pipeline timing."""

    print(f"Query: {query}")
    print("=" * 60)

    # Graph-RAG pipeline
    print("\n[Graph-RAG Pipeline]")
    graph_pipeline = GraphRAGPipeline()
    graph_result = graph_pipeline.process_query(query, skip_verification=True)

    print(f"Status: {graph_result['status']}")
    if graph_result["status"] == "success":
        print(f"Documents: {graph_result['selected_docs']}")
        print(f"Facts: {len(graph_result['facts'])}")
        print(f"Answer preview: {graph_result['answer'][:200]}...")

    print("\nTimings:")
    for stage, t in graph_result["timings"].items():
        print(f"  {stage}: {t:.2f}s")

    # Show retrieval debug
    if "retrieval_debug" in graph_result:
        debug = graph_result["retrieval_debug"]
        print(f"\nRetrieval debug:")
        print(f"  Query entities: {debug.get('query_entities', [])}")
        print(f"  Matched entities: {debug.get('matched_entities', [])[:5]}")


if __name__ == "__main__":
    graph_file = "data/knowledge_graph.json"

    if not Path(graph_file).exists():
        print(f"Error: {graph_file} not found.")
        print("Run these steps first:")
        print("  1. python src/v2/graph_rag/extract_entities.py")
        print("  2. python src/v2/graph_rag/build_graph.py")
        exit(1)

    # Test queries
    queries = [
        "What credit score do I need for a mortgage?",
        "How does the 50/30/20 rule work?",
        "What's the difference between FHA and VA loans?",
    ]

    for query in queries:
        compare_pipelines(query)
        print("\n" + "=" * 60 + "\n")
