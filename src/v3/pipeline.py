"""
V3 Pipeline — Embedding-Based RAG with Hybrid Retrieval

Fast pipeline targeting <10s latency:
1. Query Rewriting (reuse V2)
2. Scope + Category (reuse V2) ── parallel ── Query Decomposition
3. Embedding + BM25 Retrieval (per sub-query, merged)
4. Reranking (Granite cross-encoder or Haiku LLM listwise, see RERANKER)
5. ARQ Generation (claims + inferences)
6. Optional Verification (reuse V2)

Uses Ministral 14B for all LLM calls (except Haiku reranker).
"""

import time
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from v2.scope import check_scope_and_categories, check_vague
from v2.selector import load_documents, get_documents_by_category
from v2.verifier import verify_all_claims, determine_final_status
from v3.retriever import retrieve_multi, retrieve
from v3.reranker import rerank, rerank_multi
from v3.llm_reranker import rerank_llm, rerank_llm_multi
from v3.generator import generate_answer, generate_answer_light, generate_clarification, synthesize_answers
from v3.decomposer import decompose_query
from v3.compressor import compress_contexts, compress_contexts_dgcc
from query_rewriter import rewrite_query_if_needed

# Hardcode Ministral 14B for V3 pipeline (scope, vague, decomposition)
V3_MODEL = "ministral-14b"

# Generator model — None means use V3_MODEL (Ministral 14B)
GENERATOR_MODEL = None

# Reranker: "granite" (cross-encoder) or "haiku" (LLM parallel pointwise)
RERANKER = "haiku"

# Candidate strategy: "doc" (all chunks from top-10 docs) or "chunk" (top-25 chunks directly)
CANDIDATE_STRATEGY = "doc"

# Multi-hop strategy: "merged" (current) | "per_subquery_rerank" | "map_reduce"
MULTI_HOP_STRATEGY = "per_subquery_rerank"


def answer(
    query: str,
    documents: list,
    conversation_history: Optional[list] = None,
    skip_verification: bool = True,
    model: str = None,
    light_mode: bool = False,
    compress: str | bool = False
) -> dict:
    """
    Run the V3 embedding pipeline.

    Args:
        query: User's question
        documents: Full document corpus
        conversation_history: Optional previous turns
        skip_verification: Skip claim verification (default True for speed)
        model: Optional model key for LLM calls (defaults to Ministral 14B)
        light_mode: Use simplified generation without ARQ (default False)
        compress: Context compression mode — True (adaptive: EXIT for single-hop, DGCC for multi-hop),
                  "dgcc" (force DGCC), "exit" (force EXIT), or False (skip)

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

    # Step 1: Scope + Category + Query Decomposition + Vague Detection (all parallel)
    # All three are independent LLM calls — run together to hide latency.
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as executor:
        scope_future = executor.submit(check_scope_and_categories, effective_query, model=llm_model)
        decomp_future = executor.submit(decompose_query, effective_query, model=llm_model)
        vague_future = executor.submit(check_vague, effective_query, model=llm_model)

        scope_result = scope_future.result()
        decomp_result = decomp_future.result()
        vague_result = vague_future.result()

    categories = scope_result["categories"]
    sub_queries = decomp_result["sub_queries"]
    scope_confidence = scope_result.get("confidence", "high")
    parallel_ms = round((time.time() - t0) * 1000)

    steps.append({
        "name": "Scope + Category",
        "duration_ms": parallel_ms,
        "data": {
            "in_scope": scope_result["in_scope"],
            "confidence": scope_confidence,
            "reason": scope_result["reason"],
            "categories": categories
        },
        "status": "pass" if scope_result["in_scope"] else "fail"
    })

    # Query type for dynamic few-shot example selection (from decomposer, zero added latency)
    query_type = decomp_result.get("query_type", "definition")

    steps.append({
        "name": "Query Decomposition",
        "duration_ms": parallel_ms,
        "data": {
            "needs_decomposition": decomp_result["needs_decomposition"],
            "sub_queries": sub_queries,
            "query_type": query_type
        },
        "status": "decomposed" if decomp_result["needs_decomposition"] else "single"
    })

    is_vague = vague_result["is_vague"]
    steps.append({
        "name": "Vague Detection",
        "duration_ms": parallel_ms,
        "data": {
            "is_vague": is_vague,
            "reason": vague_result["reason"]
        },
        "status": "vague" if is_vague else "pass"
    })

    # Confidence-aware OOS gating:
    # - High/medium confidence OOS → reject immediately (scope checker is fairly sure)
    # - Low confidence OOS → let retrieval verify (genuinely uncertain cases)
    borderline_oos = False
    if not scope_result["in_scope"]:
        if scope_confidence in ("high", "medium"):
            return {
                "query": query,
                "effective_query": effective_query if effective_query != query else None,
                "status": "out_of_scope",
                "reason": scope_result["reason"],
                "suggested_followup": scope_result.get("suggested_followup"),
                "steps": steps,
                "total_time_ms": round((time.time() - start_time) * 1000)
            }
        else:
            # Low confidence: genuinely uncertain, let retrieval decide
            borderline_oos = True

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

    # Step 2: Embedding + BM25 Retrieval (per sub-query, merged)
    t0 = time.time()
    candidate_docs, retrieval_debug = retrieve_multi(
        sub_queries, documents, categories=None, top_k=10
    )
    retrieval_ms = round((time.time() - t0) * 1000)
    steps.append({
        "name": "Embedding + BM25 Retrieval",
        "duration_ms": retrieval_ms,
        "data": {
            "total_chunks": retrieval_debug["total_chunks"],
            "filtered_chunks": retrieval_debug["filtered_chunks"],
            "candidates": len(candidate_docs),
            "sub_queries_used": sub_queries,
            "decomposed_results": retrieval_debug.get("decomposed_queries", []),
            "documents": [{"title": d["title"], "doc_id": d["doc_id"]} for d in candidate_docs],
            "top_chunks": retrieval_debug["top_chunks"][:10]
        },
        "status": "pass" if candidate_docs else "fail"
    })

    if not candidate_docs:
        if borderline_oos:
            # Retrieval found nothing — confirm OOS
            steps[-1]["data"]["borderline_oos_resolved"] = "confirmed_oos"
            return {
                "query": query,
                "effective_query": effective_query if effective_query != query else None,
                "status": "out_of_scope",
                "reason": scope_result["reason"],
                "suggested_followup": scope_result.get("suggested_followup"),
                "steps": steps,
                "total_time_ms": round((time.time() - start_time) * 1000)
            }
        return {
            "query": query,
            "effective_query": effective_query if effective_query != query else None,
            "status": "insufficient_context",
            "reason": "No relevant documents found via embedding search.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Borderline OOS resolution: use top retrieval score as evidence
    # If the best retrieval hit scores well, the query IS answerable from our corpus.
    # Threshold calibrated on dev set — 0.35 combined score (0.8*emb + 0.2*bm25).
    RETRIEVAL_OOS_THRESHOLD = 0.35
    if borderline_oos:
        top_chunks = retrieval_debug.get("top_chunks", [])
        top_score = top_chunks[0]["score"] if top_chunks else 0
        if top_score < RETRIEVAL_OOS_THRESHOLD:
            # Low retrieval score confirms OOS
            steps[-1]["data"]["borderline_oos_resolved"] = "confirmed_oos"
            steps[-1]["data"]["top_retrieval_score"] = round(float(top_score), 4)
            return {
                "query": query,
                "effective_query": effective_query if effective_query != query else None,
                "status": "out_of_scope",
                "reason": scope_result["reason"],
                "suggested_followup": scope_result.get("suggested_followup"),
                "steps": steps,
                "total_time_ms": round((time.time() - start_time) * 1000)
            }
        else:
            # Retrieval found relevant content — override to in-scope
            steps[-1]["data"]["borderline_oos_resolved"] = "overridden_to_in_scope"
            steps[-1]["data"]["top_retrieval_score"] = round(float(top_score), 4)

    # Step 2b+3: Build chunk docs + Rerank
    # Three strategies controlled by MULTI_HOP_STRATEGY:
    #   "merged"              — current: retrieve_multi + rerank against full query
    #   "per_subquery_rerank" — rerank each sub-query independently, merge top results
    #   "map_reduce"          — full sub-pipeline per sub-query, then synthesize
    is_decomposed = decomp_result["needs_decomposition"] and len(sub_queries) > 1

    if is_decomposed and MULTI_HOP_STRATEGY == "per_subquery_rerank":
        # Strategy A: per-subquery retrieve+rerank, combined generation
        # Each sub-query is reranked independently so chunks matching ONE sub-query
        # aren't penalized for not matching the full compound query.
        t0 = time.time()
        RERANK_MODEL = "claude-haiku"

        def _per_sq_retrieve_and_rerank(sq):
            _, sq_debug = retrieve(sq, documents, categories=None, top_k=10)
            sq_chunk_docs, _, sq_retrieval_scores = _build_chunk_docs_from_debug(
                sq_debug, documents, CANDIDATE_STRATEGY)
            if not sq_chunk_docs:
                return sq, [], []
            sq_reranked, sq_details = rerank_llm(sq, sq_chunk_docs, sq_retrieval_scores,
                                                  top_k=6, model=RERANK_MODEL)
            return sq, sq_reranked, sq_details

        with ThreadPoolExecutor(max_workers=len(sub_queries)) as executor:
            futures = [executor.submit(_per_sq_retrieve_and_rerank, sq) for sq in sub_queries]
            sq_results = [f.result() for f in futures]

        # Merge: dedup by chunk_id, keep max score
        merged_chunks = {}  # chunk_id → (chunk_doc, score)
        per_sq_details = {}
        for sq, sq_reranked, sq_details in sq_results:
            per_sq_details[sq] = sq_details
            for doc, score in sq_reranked:
                cid = doc.get("chunk_id", doc["doc_id"])
                if cid not in merged_chunks or score > merged_chunks[cid][1]:
                    merged_chunks[cid] = (doc, score)

        sorted_merged = sorted(merged_chunks.values(), key=lambda x: x[1], reverse=True)[:6]
        relevant_chunk_docs = [doc for doc, _ in sorted_merged]
        low_confidence = False

        rerank_ms = round((time.time() - t0) * 1000)
        steps.append({
            "name": "Per-Subquery Retrieval + Reranking",
            "duration_ms": rerank_ms,
            "data": {
                "strategy": "per_subquery_rerank",
                "per_subquery": per_sq_details,
                "merged_count": len(merged_chunks),
                "selected": len(relevant_chunk_docs),
                "documents": [{"title": d["title"], "doc_id": d["doc_id"], "chunk_id": d.get("chunk_id")} for d in relevant_chunk_docs],
            },
            "status": "pass" if relevant_chunk_docs else "fail"
        })

    elif is_decomposed and MULTI_HOP_STRATEGY == "map_reduce":
        # Strategy B: full sub-pipeline per query, then synthesize
        # Each sub-query gets its own retrieve → rerank → generate cycle.
        # Sub-answers are then synthesized into a unified response.
        t0 = time.time()
        RERANK_MODEL = "claude-haiku"
        gen_model = GENERATOR_MODEL or llm_model

        def _per_sq_full_pipeline(sq):
            _, sq_debug = retrieve(sq, documents, categories=None, top_k=10)
            sq_chunk_docs, _, sq_retrieval_scores = _build_chunk_docs_from_debug(
                sq_debug, documents, CANDIDATE_STRATEGY)
            if not sq_chunk_docs:
                return {"sub_query": sq, "answer": None, "sources": [], "rerank_details": []}
            sq_reranked, sq_details = rerank_llm(sq, sq_chunk_docs, sq_retrieval_scores,
                                                  top_k=6, model=RERANK_MODEL)
            sq_relevant = [doc for doc, _ in sq_reranked]
            if not sq_relevant:
                return {"sub_query": sq, "answer": None, "sources": [], "rerank_details": sq_details}
            gen = generate_answer(sq, sq_relevant, model=gen_model)
            return {
                "sub_query": sq,
                "answer": gen.get("answer"),
                "sources": gen.get("sources", []),
                "rerank_details": sq_details
            }

        with ThreadPoolExecutor(max_workers=len(sub_queries)) as executor:
            futures = [executor.submit(_per_sq_full_pipeline, sq) for sq in sub_queries]
            sub_results = [f.result() for f in futures]

        map_ms = round((time.time() - t0) * 1000)
        steps.append({
            "name": "Map Phase",
            "duration_ms": map_ms,
            "data": {
                "strategy": "map_reduce",
                "sub_pipelines": [{
                    "sub_query": r["sub_query"],
                    "has_answer": bool(r.get("answer")),
                    "sources": r.get("sources", []),
                    "rerank_details": r.get("rerank_details", [])
                } for r in sub_results],
            },
            "status": "pass" if any(r.get("answer") for r in sub_results) else "fail"
        })

        # Reduce: synthesize sub-answers into unified response
        t0 = time.time()
        sub_answers = [r for r in sub_results if r.get("answer")]
        if not sub_answers:
            return {
                "query": query,
                "effective_query": effective_query if effective_query != query else None,
                "status": "insufficient_context",
                "reason": "No sub-answers generated in map phase.",
                "steps": steps,
                "total_time_ms": round((time.time() - start_time) * 1000)
            }

        generation = synthesize_answers(effective_query, sub_answers, model=gen_model)
        reduce_ms = round((time.time() - t0) * 1000)
        steps.append({
            "name": "Reduce Phase (Synthesis)",
            "duration_ms": reduce_ms,
            "data": {
                "sub_answers_count": len(sub_answers),
                "answer": generation.get("answer"),
                "sources": generation.get("sources", []),
                "status": generation.get("status")
            },
            "status": "pass" if generation.get("answer") else "fail"
        })

        # Skip verification for map-reduce (sub-answers already grounded)
        steps.append({
            "name": "Claim Verification",
            "duration_ms": 0,
            "data": {"skipped": True, "reason": "map_reduce strategy"},
            "status": "skipped"
        })

        return {
            "query": query,
            "effective_query": effective_query if effective_query != query else None,
            "status": generation.get("status", "answered"),
            "answer": generation.get("answer"),
            "sources": generation.get("sources", []),
            "claims": generation.get("claims", []),
            "inferences": generation.get("inferences", []),
            "gaps": generation.get("gaps"),
            "warnings": [],
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    else:
        # Current merged strategy (also used for single-hop queries)
        # Build chunk-level docs, rerank against full query, then generate.
        chunk_docs, chunk_map, retrieval_scores = _build_chunk_docs_from_debug(
            retrieval_debug, documents, CANDIDATE_STRATEGY)

        t0 = time.time()
        doc_subquery_map = retrieval_debug.get("doc_best_subquery", {})
        chunk_subquery_map = retrieval_debug.get("chunk_best_subquery", {})
        merged_is_decomposed = decomp_result["needs_decomposition"] and (doc_subquery_map or chunk_subquery_map)

        if RERANKER == "granite":
            # --- Granite cross-encoder ---
            if merged_is_decomposed:
                reranked = rerank_multi(sub_queries, chunk_docs, doc_subquery_map, top_k=6)
            else:
                reranked = rerank(effective_query, chunk_docs, top_k=6)
            rerank_ms = round((time.time() - t0) * 1000)

            # Score-floor cutoff (Granite outputs [0, 1] sigmoid scores)
            CE_SCORE_FLOOR = 0.05 if merged_is_decomposed else 0.1
            CE_CONFIDENCE = 0.3

            kept = [(doc, float(score)) for doc, score in reranked if float(score) >= CE_SCORE_FLOOR]
            if not kept:
                kept = [(reranked[0][0], float(reranked[0][1]))]

            top_score = float(reranked[0][1]) if reranked else 0.0
            low_confidence = top_score < CE_CONFIDENCE
            relevant_chunk_docs = [doc for doc, _ in kept]
            relevant_doc_ids = list(dict.fromkeys(d["doc_id"] for d in relevant_chunk_docs))

            cutoff_info = {
                "method": "cross_encoder_floor",
                "kept": len(relevant_chunk_docs),
                "total_candidates": len(reranked),
                "low_confidence": low_confidence,
                "floor": CE_SCORE_FLOOR,
                "top_score": round(top_score, 4),
            }

            steps.append({
                "name": "Cross-Encoder Reranking",
                "duration_ms": rerank_ms,
                "data": {
                    "candidates_in": len(chunk_docs),
                    "reranked": [{"doc_id": d["doc_id"], "chunk_id": d.get("chunk_id"), "score": round(float(s), 4)} for d, s in reranked],
                    "cutoff": cutoff_info,
                    "selected": len(relevant_chunk_docs),
                    "low_confidence": low_confidence,
                    "documents": [{"title": d["title"], "doc_id": d["doc_id"], "chunk_id": d.get("chunk_id")} for d in relevant_chunk_docs],
                },
                "status": "pass" if relevant_chunk_docs and not low_confidence else "low_confidence" if low_confidence else "fail"
            })

        else:
            # --- Haiku parallel pointwise reranker ---
            RERANK_MODEL = "claude-haiku"

            # Use chunk-level subquery map for multi-hop, falling back to doc-level
            effective_subquery_map = chunk_subquery_map if chunk_subquery_map else doc_subquery_map

            if merged_is_decomposed:
                reranked, rerank_details = rerank_llm_multi(effective_query, sub_queries, chunk_docs,
                                            effective_subquery_map, retrieval_scores,
                                            top_k=6, model=RERANK_MODEL)
            else:
                reranked, rerank_details = rerank_llm(effective_query, chunk_docs, retrieval_scores,
                                      top_k=6, model=RERANK_MODEL)
            rerank_ms = round((time.time() - t0) * 1000)

            low_confidence = False
            # reranked is already filtered by relevance_floor in the reranker
            relevant_chunk_docs = [doc for doc, _ in reranked]
            relevant_doc_ids = list(dict.fromkeys(d["doc_id"] for d in relevant_chunk_docs))

            steps.append({
                "name": "LLM Reranking",
                "duration_ms": rerank_ms,
                "data": {
                    "candidates_in": len(chunk_docs),
                    "rerank_details": rerank_details,
                    "selected": len(relevant_chunk_docs),
                    "low_confidence": low_confidence,
                    "documents": [{"title": d["title"], "doc_id": d["doc_id"], "chunk_id": d.get("chunk_id")} for d in relevant_chunk_docs],
                },
                "status": "pass" if relevant_chunk_docs else "fail"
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

    # Step 3b: If reranker confidence is low (Granite only), ask clarifying question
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

    # Step 3c: Context Compression
    # Normalize compress flag:
    #   True → adaptive (EXIT for single-hop, DGCC for multi-hop)
    #   "dgcc" → force DGCC, "exit" → force EXIT, False → skip
    compress_mode = None
    if compress is True:
        compress_mode = "dgcc" if len(sub_queries) > 1 else "exit"
    elif compress == "dgcc":
        compress_mode = "dgcc"
    elif compress == "exit":
        compress_mode = "exit"

    if compress_mode == "dgcc":
        t0 = time.time()
        compressed_docs, comp_stats = compress_contexts_dgcc(
            effective_query, sub_queries, relevant_chunk_docs
        )
        steps.append({
            "name": "Context Compression (DGCC)",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": comp_stats,
            "status": "pass" if compressed_docs else "fail"
        })
        if compressed_docs:
            relevant_chunk_docs = compressed_docs
    elif compress_mode == "exit":
        t0 = time.time()
        compressed_docs, comp_stats = compress_contexts(effective_query, relevant_chunk_docs)
        comp_stats["method"] = "exit"
        steps.append({
            "name": "Context Compression (EXIT)",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": comp_stats,
            "status": "pass" if compressed_docs else "fail"
        })
        if compressed_docs:
            relevant_chunk_docs = compressed_docs
    else:
        steps.append({
            "name": "Context Compression",
            "duration_ms": 0,
            "data": {"skipped": True},
            "status": "skipped"
        })

    # Step 4: Answer Generation
    t0 = time.time()
    gen_model = GENERATOR_MODEL or llm_model
    if light_mode:
        generation = generate_answer_light(effective_query, relevant_chunk_docs, model=gen_model)
        gen_step_name = "Answer Generation (Light)"
    else:
        generation = generate_answer(effective_query, relevant_chunk_docs, model=gen_model,
                                      sub_queries=sub_queries, query_type=query_type)
        gen_step_name = "Answer Generation"
    steps.append({
        "name": gen_step_name,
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

    # Step 5: Optional Verification (always skipped in light mode)
    warnings = []
    final_status = generation["status"]

    if light_mode or skip_verification:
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
        "effective_query": effective_query if effective_query != query else None,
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


def _build_chunk_docs_from_debug(retrieval_debug, documents, candidate_strategy="doc"):
    """Build chunk-level docs from retrieval debug info.

    Extracts chunk data from retrieval debug and builds chunk_doc dicts
    suitable for reranking. Used by all three multi-hop strategies to avoid
    code duplication.

    Returns: (chunk_docs, chunk_map, retrieval_scores)
    """
    chunk_docs = []
    chunk_map = {}
    retrieval_scores = {}
    full_doc_map = {d["doc_id"]: d for d in documents}

    def _build_one(chunk, doc_id):
        full_doc = full_doc_map.get(doc_id)
        if not full_doc:
            return None
        header = chunk.get("contextual_header", "")
        chunk_text = chunk.get("text", "")
        chunk_id = chunk.get("chunk_id", doc_id)
        if not chunk_text:
            return None
        cd = {
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "title": full_doc["title"],
            "text": f"{header}\n\n{chunk_text}" if header else chunk_text,
        }
        chunk_docs.append(cd)
        chunk_map[chunk_id] = cd
        retrieval_scores[chunk_id] = chunk.get("score", 0)
        return cd

    if candidate_strategy == "chunk":
        for chunk in retrieval_debug.get("top_chunks_raw", []):
            _build_one(chunk, chunk["doc_id"])
    else:
        all_doc_chunks = retrieval_debug.get("all_doc_chunks", {})
        for doc_id, chunks_list in all_doc_chunks.items():
            for chunk in chunks_list:
                _build_one(chunk, doc_id)

    # Fallback: if chunk assembly fails, use best-chunk-per-doc from top_chunks
    if not chunk_docs:
        top_chunks = retrieval_debug.get("top_chunks", [])
        for tc in top_chunks[:10]:
            best = tc.get("best_chunk", {})
            _build_one(best, tc["doc_id"])

    return chunk_docs, chunk_map, retrieval_scores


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
