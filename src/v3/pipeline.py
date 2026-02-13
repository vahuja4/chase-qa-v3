"""
V3 Pipeline — Embedding-Based RAG with Hybrid Retrieval

Fast pipeline targeting <10s latency:
1. Query Rewriting (reuse V2)
2. Scope + Category (reuse V2)
3. Embedding + BM25 Retrieval (new)
4. ARQ Generation (claims + inferences)
5. Optional Verification (reuse V2)

Uses Ministral 14B for all LLM calls.
"""

import time
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from v2.scope import check_scope_and_categories
from v2.selector import load_documents, get_documents_by_category
from v2.verifier import verify_all_claims, determine_final_status
from v3.retriever import retrieve
from v3.generator import generate_answer, generate_clarification
from query_rewriter import rewrite_query_if_needed

# Hardcode Ministral 14B for V3 pipeline
V3_MODEL = "ministral-14b"


def answer(
    query: str,
    documents: list,
    conversation_history: Optional[list] = None,
    skip_verification: bool = True,
    model: str = None
) -> dict:
    """
    Run the V3 embedding pipeline.

    Args:
        query: User's question
        documents: Full document corpus
        conversation_history: Optional previous turns
        skip_verification: Skip claim verification (default True for speed)
        model: Optional model key for LLM calls (defaults to Ministral 14B)

    Returns:
        Same response structure as V2 pipeline:
        {
            query, effective_query, status, answer, sources,
            claims, inferences, gaps, warnings, steps, total_time_ms
        }
    """
    # Use Ministral 14B unless explicitly overridden
    llm_model = model or V3_MODEL

    steps = []
    start_time = time.time()

    # Step 1: Scope + Category
    t0 = time.time()
    scope_result = check_scope_and_categories(query, model=llm_model)
    categories = scope_result["categories"]
    steps.append({
        "name": "Scope + Category",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "in_scope": scope_result["in_scope"],
            "reason": scope_result["reason"],
            "categories": categories
        },
        "status": "pass" if scope_result["in_scope"] else "fail"
    })

    if not scope_result["in_scope"]:
        return {
            "query": query,
            "effective_query": None,
            "status": "out_of_scope",
            "reason": scope_result["reason"],
            "suggested_followup": scope_result.get("suggested_followup"),
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 2: Embedding + BM25 Retrieval
    t0 = time.time()
    relevant_docs, retrieval_debug = retrieve(
        query, documents, categories=categories, top_k=6
    )
    low_confidence = retrieval_debug.get("cutoff", {}).get("low_confidence", False)
    steps.append({
        "name": "Embedding + BM25 Retrieval",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "total_chunks": retrieval_debug["total_chunks"],
            "filtered_chunks": retrieval_debug["filtered_chunks"],
            "selected": len(relevant_docs),
            "low_confidence": low_confidence,
            "documents": [{"title": d["title"], "doc_id": d["doc_id"]} for d in relevant_docs],
            "cutoff": retrieval_debug.get("cutoff", {}),
            "top_chunks": retrieval_debug["top_chunks"][:6]
        },
        "status": "pass" if relevant_docs and not low_confidence else "low_confidence" if low_confidence else "fail"
    })

    if not relevant_docs:
        return {
            "query": query,
            "effective_query": None,
            "status": "insufficient_context",
            "reason": "No relevant documents found via embedding search.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 2b: If retrieval confidence is low, ask a clarifying question instead
    # of generating a potentially noisy answer from weak matches.
    # This handles vague queries like "i am so wasteful" where the user's intent
    # doesn't map cleanly to any document — better to ask than guess.
    if low_confidence:
        t0 = time.time()
        clarification = generate_clarification(query, relevant_docs, model=llm_model)
        steps.append({
            "name": "Clarification Generation",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "clarifying_question": clarification["clarifying_question"],
                "suggested_topics": clarification["suggested_topics"]
            },
            "status": "pass"
        })
        return {
            "query": query,
            "effective_query": None,
            "status": "needs_clarification",
            "answer": clarification["clarifying_question"],
            "suggested_topics": clarification["suggested_topics"],
            "sources": [],
            "claims": [],
            "inferences": [],
            "gaps": None,
            "warnings": [],
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 3: ARQ Answer Generation (claims + inferences)
    t0 = time.time()
    generation = generate_answer(query, relevant_docs, model=llm_model)
    steps.append({
        "name": "Answer Generation",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "answer": generation["answer"],
            "claims": generation["claims"],
            "inferences": generation.get("inferences", []),
            "sources": generation["sources"],
            "gaps": generation["gaps"],
            "status": generation["status"]
        },
        "status": "pass" if generation["answer"] else "fail"
    })

    if not generation["answer"]:
        return {
            "query": query,
            "effective_query": None,
            "status": "insufficient_context",
            "reason": generation["gaps"] or "Could not generate answer.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 4: Optional Verification
    warnings = []
    final_status = generation["status"]

    if skip_verification:
        steps.append({
            "name": "Claim Verification",
            "duration_ms": 0,
            "data": {"skipped": True},
            "status": "skipped"
        })
    else:
        t0 = time.time()
        claims = generation.get("claims", [])
        if claims:
            # Build facts from documents for verification
            # In V3, fact_index in claims maps to document index [0], [1], etc.
            doc_facts = _build_doc_facts(relevant_docs)
            verification = verify_all_claims(claims, doc_facts, model=llm_model)
            final_status = determine_final_status(generation["status"], verification)
            steps.append({
                "name": "Claim Verification",
                "duration_ms": round((time.time() - t0) * 1000),
                "data": {
                    "supported": verification["supported_count"],
                    "total": verification["total_claims"],
                    "all_supported": verification["all_supported"],
                    "results": verification["results"]
                },
                "status": "pass" if verification["all_supported"] else "partial"
            })
            if not verification["all_supported"]:
                for r in verification["results"]:
                    if not r["supported"]:
                        warnings.append(f"Unverified: {r['claim']}")
        else:
            steps.append({
                "name": "Claim Verification",
                "duration_ms": round((time.time() - t0) * 1000),
                "data": {"skipped": True, "reason": "No claims to verify"},
                "status": "skipped"
            })

    return {
        "query": query,
        "effective_query": None,
        "status": final_status,
        "answer": generation["answer"],
        "sources": generation["sources"],
        "claims": generation.get("claims", []),
        "inferences": generation.get("inferences", []),
        "gaps": generation["gaps"],
        "warnings": warnings,
        "steps": steps,
        "total_time_ms": round((time.time() - start_time) * 1000)
    }


def _build_doc_facts(documents: list) -> list:
    """
    Build fact entries from documents for V2 verifier compatibility.

    Each document becomes a fact entry where:
    - fact: summary from the document title
    - quote: first 1000 chars of document text (enough context for verification)
    - title/doc_id: for source tracking

    The verifier uses these to check if claims are supported by the source text.
    """
    facts = []
    for doc in documents:
        text = doc["text"]
        # Use a generous quote length so the verifier has enough context
        quote = text[:1000] if len(text) > 1000 else text
        facts.append({
            "fact": f"Content from: {doc['title']}",
            "quote": quote,
            "doc_id": doc["doc_id"],
            "title": doc["title"]
        })
    return facts
