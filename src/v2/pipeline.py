"""
V2 Pipeline - Document-Level RAG with LLM Selection

Clean implementation with:
- Full documents (not chunks)
- LLM-based document selection (batched)
- Extract-then-generate
- Per-claim verification
"""

import json
import time
import sys
from pathlib import Path
from typing import Optional

# Add parent src to path for llm_client
sys.path.insert(0, str(Path(__file__).parent.parent))

from v2.scope import check_scope_and_categories
from v2.selector import load_documents, get_documents_by_category, select_relevant_documents
from v2.extractor import extract_facts_parallel, aggregate_facts
from v2.generator import generate_answer, format_answer_with_sources
from v2.verifier import verify_all_claims, determine_final_status
from query_rewriter import rewrite_query_if_needed


class Pipeline:
    """
    V2 RAG Pipeline for Chase Financial Education Q&A.
    """

    def __init__(self, documents_path: str = "data/documents.json"):
        """Initialize pipeline with document corpus."""
        self.documents = load_documents(documents_path)
        print(f"Loaded {len(self.documents)} documents")

    def answer(self, query: str, conversation_history: Optional[list] = None) -> dict:
        """
        Process a query through the full pipeline.

        Args:
            query: User's question
            conversation_history: Optional previous turns (for future use)

        Returns:
            Full response dict with answer, sources, status, and debug info
        """
        start_time = time.time()
        debug = {"timings": {}}

        # Stage 0: Query Rewriting (acronym expansion + multi-turn resolution)
        t0 = time.time()
        rewrite_result = rewrite_query_if_needed(conversation_history, query)
        effective_query = rewrite_result["rewritten_query"]
        debug["timings"]["rewrite"] = round(time.time() - t0, 2)
        debug["rewrite"] = {
            "original": query,
            "rewritten": effective_query,
            "was_rewritten": rewrite_result["was_rewritten"]
        }

        # Stage 1: Scope + Category (parallel)
        t0 = time.time()
        scope_result = check_scope_and_categories(effective_query)
        debug["timings"]["scope_category"] = round(time.time() - t0, 2)
        debug["scope"] = scope_result

        if not scope_result["in_scope"]:
            return self._build_response(
                status="out_of_scope",
                query=query,
                answer=None,
                sources=[],
                reason=scope_result["reason"],
                suggested_followup=scope_result.get("suggested_followup"),
                debug=debug,
                total_time=time.time() - start_time
            )

        # Stage 2: Document Selection (batched, parallel)
        t0 = time.time()
        candidate_docs = get_documents_by_category(self.documents, scope_result["categories"])
        debug["candidate_docs"] = len(candidate_docs)

        relevant_doc_ids = select_relevant_documents(effective_query, candidate_docs)
        relevant_docs = [d for d in candidate_docs if d["doc_id"] in relevant_doc_ids]
        debug["timings"]["selection"] = round(time.time() - t0, 2)
        debug["selected_docs"] = [d["title"] for d in relevant_docs]

        if not relevant_docs:
            return self._build_response(
                status="insufficient_context",
                query=query,
                answer=None,
                sources=[],
                reason="No relevant documents found for this query.",
                debug=debug,
                total_time=time.time() - start_time
            )

        # Stage 3: Extraction (parallel, 1 call per doc)
        # Cap documents - more docs = diminishing returns
        MAX_EXTRACTION_DOCS = 6
        if len(relevant_docs) > MAX_EXTRACTION_DOCS:
            relevant_docs = relevant_docs[:MAX_EXTRACTION_DOCS]
            debug["docs_capped"] = True

        t0 = time.time()
        extraction_results = extract_facts_parallel(effective_query, relevant_docs)
        aggregated = aggregate_facts(extraction_results)
        debug["timings"]["extraction"] = round(time.time() - t0, 2)
        debug["extraction"] = {
            "docs_with_facts": aggregated["docs_with_facts"],
            "total_facts": aggregated["total_facts"]
        }

        # Stage 4: Sufficiency Check
        if aggregated["total_facts"] == 0:
            return self._build_response(
                status="insufficient_context",
                query=query,
                answer=None,
                sources=[],
                reason="No relevant facts found in the documents.",
                debug=debug,
                total_time=time.time() - start_time
            )

        # Stage 5: Generation (1 call)
        t0 = time.time()
        generation = generate_answer(effective_query, aggregated["all_facts"])
        debug["timings"]["generation"] = round(time.time() - t0, 2)
        debug["generation"] = {
            "status": generation["status"],
            "claims_count": len(generation["claims"]),
            "gaps": generation["gaps"]
        }

        if generation["status"] == "insufficient_context":
            return self._build_response(
                status="insufficient_context",
                query=query,
                answer=None,
                sources=[],
                reason=generation["gaps"] or "Could not generate answer from available facts.",
                debug=debug,
                total_time=time.time() - start_time
            )

        # Stage 6: Verification (parallel, 1 call per claim)
        t0 = time.time()
        verification = verify_all_claims(generation["claims"], aggregated["all_facts"])
        debug["timings"]["verification"] = round(time.time() - t0, 2)
        debug["verification"] = {
            "supported": verification["supported_count"],
            "total": verification["total_claims"],
            "all_supported": verification["all_supported"]
        }

        # Determine final status
        final_status = determine_final_status(generation["status"], verification)

        # Format answer with sources
        formatted = format_answer_with_sources(
            generation["answer"],
            generation["claims"],
            aggregated["all_facts"],
            generation.get("inferences")
        )

        # Build warnings if verification failed some claims
        warnings = []
        if not verification["all_supported"]:
            for r in verification["results"]:
                if not r["supported"]:
                    warnings.append(f"Unverified claim: {r['claim']}")

        return self._build_response(
            status=final_status,
            query=query,
            answer=formatted["answer"],
            sources=formatted["sources"],
            warnings=warnings,
            gaps=generation["gaps"],
            debug=debug,
            total_time=time.time() - start_time
        )

    def _build_response(
        self,
        status: str,
        query: str,
        answer: Optional[str],
        sources: list,
        reason: str = None,
        suggested_followup: str = None,
        warnings: list = None,
        gaps: str = None,
        debug: dict = None,
        total_time: float = 0
    ) -> dict:
        """Build standardized response dict."""
        response = {
            "status": status,
            "query": query,
            "answer": answer,
            "sources": sources,
            "warnings": warnings or [],
            "total_time_ms": round(total_time * 1000)
        }

        if reason:
            response["reason"] = reason
        if suggested_followup:
            response["suggested_followup"] = suggested_followup
        if gaps:
            response["gaps"] = gaps
        if debug:
            response["debug"] = debug

        return response


def main():
    """Test the pipeline."""
    pipeline = Pipeline()

    test_queries = [
        "What credit score do I need for a mortgage?",
        "What's the difference between checking and savings accounts?",
        "Should I invest in Tesla stock?",
        "How can I build my credit score?",
    ]

    for query in test_queries:
        print("\n" + "=" * 70)
        print(f"Query: {query}")
        print("=" * 70)

        result = pipeline.answer(query)

        print(f"\nStatus: {result['status']}")
        if result["answer"]:
            print(f"\nAnswer: {result['answer'][:500]}...")
        if result["sources"]:
            print(f"\nSources: {[s['title'] for s in result['sources']]}")
        if result.get("reason"):
            print(f"\nReason: {result['reason']}")
        if result["warnings"]:
            print(f"\nWarnings: {result['warnings']}")

        print(f"\nTime: {result['total_time_ms']}ms")
        if "debug" in result:
            print(f"Timings: {result['debug'].get('timings', {})}")


if __name__ == "__main__":
    main()
