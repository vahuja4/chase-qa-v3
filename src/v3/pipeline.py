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

import math
import time
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from v2.scope import check_scope_and_categories, check_vague
from v2.selector import load_documents, get_documents_by_category
from v2.verifier import verify_all_claims, determine_final_status
from v3.retriever import retrieve, _dynamic_cutoff
from v3.reranker import rerank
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

    # Step 0: Query Rewriting (acronym expansion + multi-turn resolution)
    effective_query = query
    if conversation_history:
        t0 = time.time()
        rewrite_result = rewrite_query_if_needed(conversation_history, query)
        effective_query = rewrite_result["rewritten_query"]
        steps.append({
            "name": "Query Rewriting",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "original_query": query,
                "rewritten_query": effective_query,
                "was_rewritten": rewrite_result["was_rewritten"]
            },
            "status": "pass" if rewrite_result["was_rewritten"] else "skipped"
        })
    else:
        # Still expand acronyms even without conversation history
        from query_rewriter import expand_acronyms
        expanded = expand_acronyms(query)
        if expanded != query:
            effective_query = expanded
            steps.append({
                "name": "Query Rewriting",
                "duration_ms": 0,
                "data": {
                    "original_query": query,
                    "rewritten_query": effective_query,
                    "was_rewritten": True
                },
                "status": "pass"
            })

    # Step 1: Scope + Category
    t0 = time.time()
    scope_result = check_scope_and_categories(effective_query, model=llm_model)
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
            "effective_query": effective_query if effective_query != query else None,
            "status": "out_of_scope",
            "reason": scope_result["reason"],
            "suggested_followup": scope_result.get("suggested_followup"),
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 1b: Vague Query Detection (separate LLM call with doc context)
    t0 = time.time()
    vague_result = check_vague(effective_query, model=llm_model)
    is_vague = vague_result["is_vague"]
    steps.append({
        "name": "Vague Detection",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "is_vague": is_vague,
            "reason": vague_result["reason"]
        },
        "status": "vague" if is_vague else "pass"
    })

    # If query is vague, ask for clarification immediately (no retrieval needed)
    if is_vague:
        t0 = time.time()
        clarification = generate_clarification(effective_query, categories=categories, model=llm_model)
        steps.append({
            "name": "Clarification Generation",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "reason": vague_result["reason"],
                "clarifying_question": clarification["clarifying_question"],
                "suggested_topics": clarification["suggested_topics"]
            },
            "status": "pass"
        })
        return {
            "query": query,
            "effective_query": effective_query if effective_query != query else None,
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

    # Step 2: Embedding + BM25 Retrieval (wider pool for reranking)
    t0 = time.time()
    candidate_docs, retrieval_debug = retrieve(
        effective_query, documents, categories=categories, top_k=10, skip_cutoff=True
    )
    retrieval_ms = round((time.time() - t0) * 1000)
    steps.append({
        "name": "Embedding + BM25 Retrieval",
        "duration_ms": retrieval_ms,
        "data": {
            "total_chunks": retrieval_debug["total_chunks"],
            "filtered_chunks": retrieval_debug["filtered_chunks"],
            "candidates": len(candidate_docs),
            "documents": [{"title": d["title"], "doc_id": d["doc_id"]} for d in candidate_docs],
            "top_chunks": retrieval_debug["top_chunks"][:10]
        },
        "status": "pass" if candidate_docs else "fail"
    })

    if not candidate_docs:
        return {
            "query": query,
            "effective_query": effective_query if effective_query != query else None,
            "status": "insufficient_context",
            "reason": "No relevant documents found via embedding search.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 2b: Build chunk-based docs for reranking. We send the winning chunk
    # per doc (highest-scoring during retrieval) prefixed with its contextual
    # header. This gives the reranker focused, query-relevant text per doc.
    chunk_docs = []
    chunk_map = {}  # doc_id → chunk_doc for lookup after reranking
    for tc in retrieval_debug["top_chunks"][:len(candidate_docs)]:
        best = tc.get("best_chunk", {})
        header = best.get("contextual_header", "")
        chunk_text = best.get("text", "")
        doc_id = tc["doc_id"]
        full_doc = next((d for d in candidate_docs if d["doc_id"] == doc_id), None)
        if full_doc and chunk_text:
            cd = {
                "doc_id": doc_id,
                "title": full_doc["title"],
                "text": f"{header}\n\n{chunk_text}" if header else chunk_text,
            }
            chunk_docs.append(cd)
            chunk_map[doc_id] = cd

    # Fallback: if chunk assembly fails, use full docs
    if not chunk_docs:
        chunk_docs = candidate_docs
        chunk_map = {d["doc_id"]: d for d in candidate_docs}

    # Step 3: Cross-encoder reranking
    t0 = time.time()
    reranked = rerank(effective_query, chunk_docs, top_k=6)
    rerank_ms = round((time.time() - t0) * 1000)

    # Normalize cross-encoder logits to [0,1] via sigmoid for dynamic cutoff.
    # Cross-encoder outputs raw logits (roughly -10 to +10), while the cutoff
    # thresholds are calibrated for 0-1 scores.
    def _sigmoid(x):
        return 1.0 / (1.0 + math.exp(-x))

    # Apply a simple score-floor cutoff for cross-encoder scores.
    # Cross-encoder logits are decisive: relevant docs score positive (>0),
    # irrelevant docs score negative. Using sigmoid, the natural boundary
    # is 0.5 (logit=0). We keep all docs above a floor and flag low confidence
    # when even the best doc scores below the floor.
    CE_SCORE_FLOOR = -2.0    # raw logit: keep docs above this floor (generous — cross-encoder
                              # trained on MS MARCO short passages, scores our longer chunks lower)
    CE_CONFIDENCE = -3.0     # raw logit: if even the best doc is below this, flag low confidence

    kept_docs = [(doc["doc_id"], float(score)) for doc, score in reranked if score >= CE_SCORE_FLOOR]
    if not kept_docs:
        # Keep at least the top doc
        kept_docs = [(reranked[0][0]["doc_id"], float(reranked[0][1]))]

    top_score = float(reranked[0][1]) if reranked else 0.0
    low_confidence = top_score < CE_CONFIDENCE
    cutoff_info = {
        "method": "cross_encoder_floor",
        "kept": len(kept_docs),
        "total_candidates": len(reranked),
        "low_confidence": low_confidence,
        "floor": CE_SCORE_FLOOR,
        "top_score": round(top_score, 4),
    }
    final_docs = kept_docs
    low_confidence = cutoff_info.get("low_confidence", False)

    # Map back to chunk docs in reranked order
    relevant_doc_ids = [doc_id for doc_id, _ in final_docs]
    relevant_chunk_docs = [chunk_map[did] for did in relevant_doc_ids if did in chunk_map]

    steps.append({
        "name": "Cross-Encoder Reranking",
        "duration_ms": rerank_ms,
        "data": {
            "candidates_in": len(chunk_docs),
            "reranked": [{"doc_id": d["doc_id"], "score": round(float(s), 4)} for d, s in reranked],
            "cutoff": cutoff_info,
            "selected": len(relevant_chunk_docs),
            "low_confidence": low_confidence,
            "documents": [{"title": chunk_map[did]["title"], "doc_id": did} for did in relevant_doc_ids if did in chunk_map],
        },
        "status": "pass" if relevant_chunk_docs and not low_confidence else "low_confidence" if low_confidence else "fail"
    })

    if not relevant_chunk_docs:
        return {
            "query": query,
            "effective_query": effective_query if effective_query != query else None,
            "status": "insufficient_context",
            "reason": "No relevant documents after reranking.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 3b: If reranker confidence is low, ask a clarifying question
    if low_confidence:
        t0 = time.time()
        clarification = generate_clarification(effective_query, categories=categories, model=llm_model)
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
            "effective_query": effective_query if effective_query != query else None,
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

    # Step 4: ARQ Answer Generation (claims + inferences)
    t0 = time.time()
    generation = generate_answer(effective_query, relevant_chunk_docs, model=llm_model)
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
            "effective_query": effective_query if effective_query != query else None,
            "status": "insufficient_context",
            "reason": generation["gaps"] or "Could not generate answer.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 5: Optional Verification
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
            doc_facts = _build_doc_facts(relevant_chunk_docs)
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
