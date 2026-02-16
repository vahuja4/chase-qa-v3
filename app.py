"""
Flask Web Interface for V2 Pipeline Testing
"""

from flask import Flask, render_template, request, jsonify, Response
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
import json as jsonlib
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "src" / "v2" / "graph_rag"))

from query_rewriter import rewrite_query_if_needed
from v2.scope import check_scope_and_categories
from v2.selector import load_documents, get_documents_by_category, select_relevant_documents
from v2.extractor import extract_facts_parallel, aggregate_facts
from v2.extractor_v3 import extract_quotes_parallel, aggregate_quotes
from v2.generator import generate_answer, format_answer_with_sources
from v2.verifier import verify_all_claims, determine_final_status
from v2.cache import llm_cache_lookup, add_to_cache
from llm_client import AVAILABLE_MODELS
from graph_retriever import GraphRetriever
from v3.pipeline import answer as v3_answer

app = Flask(__name__)

# Load documents once at startup
DOCUMENTS = load_documents("data/documents_with_metadata.json")
print(f"Loaded {len(DOCUMENTS)} documents")

# Load graph retriever once at startup
GRAPH_RETRIEVER = None
try:
    GRAPH_RETRIEVER = GraphRetriever()
    print(f"Loaded knowledge graph with {len(GRAPH_RETRIEVER.entity_nodes)} entities")
except Exception as e:
    print(f"Warning: Could not load knowledge graph: {e}")


@app.route("/graph")
def graph_page():
    return render_template("graph.html")


@app.route("/slides")
def slides_page():
    return render_template("slides.html")


@app.route("/api/graph")
def get_graph_data():
    """Return knowledge graph data for visualization."""
    import json as jsonlib
    min_mentions = int(request.args.get("min_mentions", 2))
    category = request.args.get("category", "all")

    with open("data/entities.json") as f:
        entities_data = jsonlib.load(f)

    with open("data/documents_with_metadata.json") as f:
        docs = jsonlib.load(f)

    doc_categories = {d["doc_id"]: d["category"] for d in docs}

    # Filter entities
    nodes = []
    node_names = set()
    for e in entities_data["entities"]:
        if e["mentions"] < min_mentions:
            continue
        if category != "all":
            cats = set(doc_categories.get(did, "") for did in e["doc_ids"])
            if category not in cats:
                continue
        nodes.append({
            "id": e["name"],
            "label": e["name"],
            "type": e["type"],
            "mentions": e["mentions"],
            "docs": len(set(e["doc_ids"]))
        })
        node_names.add(e["name"])

    # Filter relationships to only include visible nodes
    edges = []
    for rel in entities_data["relationships"]:
        if rel["from"] in node_names and rel["to"] in node_names:
            edges.append({
                "from": rel["from"],
                "to": rel["to"],
                "relation": rel["relation"]
            })

    return jsonify({"nodes": nodes, "edges": edges})


@app.route("/api/models")
def get_models():
    """Return available models for comparison."""
    models = [
        {"key": key, "name": config["name"], "provider": config["provider"]}
        for key, config in AVAILABLE_MODELS.items()
    ]
    return jsonify({"models": models})


@app.route("/")
def index():
    return render_template("index.html")


def build_conversation_history(conversation: list) -> list:
    """Convert frontend conversation format to rewriter format."""
    history = []
    for turn in conversation:
        # Each turn has 'query' and 'response'
        history.append({"role": "user", "content": turn.get("query", "")})
        response = turn.get("response", {})
        if response.get("answer"):
            history.append({"role": "assistant", "content": response["answer"]})
        elif response.get("reason"):
            history.append({"role": "assistant", "content": response["reason"]})
    return history


def run_pipeline_steps(query: str, effective_query: str, was_rewritten: bool, model: str = None, use_quotes: bool = False, skip_verification: bool = False):
    """Run the full pipeline and return result with steps."""
    steps = []
    start_time = time.time()

    # Step 1: Scope + Category (combined in one LLM call)
    t0 = time.time()
    scope_result = check_scope_and_categories(effective_query, model=model)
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
            "effective_query": effective_query if was_rewritten else None,
            "status": "out_of_scope",
            "reason": scope_result["reason"],
            "suggested_followup": scope_result.get("suggested_followup"),
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 2: Document Selection
    t0 = time.time()
    candidate_docs = get_documents_by_category(DOCUMENTS, categories)
    relevant_ids = select_relevant_documents(effective_query, candidate_docs, model=model)
    relevant_docs = [d for d in candidate_docs if d["doc_id"] in relevant_ids]
    steps.append({
        "name": "Document Selection",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "candidates": len(candidate_docs),
            "selected": len(relevant_docs),
            "documents": [{"title": d["title"], "doc_id": d["doc_id"]} for d in relevant_docs]
        },
        "status": "pass" if relevant_docs else "fail"
    })

    if not relevant_docs:
        return {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": "insufficient_context",
            "reason": "No relevant documents found.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 3: Fact/Quote Extraction
    t0 = time.time()
    if use_quotes:
        extraction_results = extract_quotes_parallel(effective_query, relevant_docs, model=model)
        aggregated = aggregate_quotes(extraction_results)
        step_name = "Quote Extraction"
    else:
        extraction_results = extract_facts_parallel(effective_query, relevant_docs, model=model)
        aggregated = aggregate_facts(extraction_results)
        step_name = "Fact Extraction"
    steps.append({
        "name": step_name,
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "docs_with_facts": aggregated["docs_with_facts"],
            "total_facts": aggregated["total_facts"],
            "facts": [
                {
                    "fact": f["fact"],
                    "quote": f["quote"][:150] + "..." if len(f["quote"]) > 150 else f["quote"],
                    "source": f["title"]
                }
                for f in aggregated["all_facts"]
            ]
        },
        "status": "pass" if aggregated["total_facts"] > 0 else "fail"
    })

    if aggregated["total_facts"] == 0:
        return {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": "insufficient_context",
            "reason": "No relevant facts extracted from documents.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 4: Answer Generation
    t0 = time.time()
    generation = generate_answer(effective_query, aggregated["all_facts"], model=model)
    steps.append({
        "name": "Answer Generation",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "answer": generation["answer"],
            "claims": generation["claims"],
            "inferences": generation.get("inferences", []),
            "gaps": generation["gaps"],
            "status": generation["status"]
        },
        "status": "pass" if generation["answer"] else "fail"
    })

    if not generation["answer"]:
        return {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": "insufficient_context",
            "reason": generation["gaps"] or "Could not generate answer.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 5: Claim Verification (optional)
    warnings = []
    if skip_verification:
        final_status = generation["status"]
        steps.append({
            "name": "Claim Verification",
            "duration_ms": 0,
            "data": {"skipped": True},
            "status": "skipped"
        })
    else:
        t0 = time.time()
        verification = verify_all_claims(generation["claims"], aggregated["all_facts"], model=model)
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
        # Build warnings
        if not verification["all_supported"]:
            for r in verification["results"]:
                if not r["supported"]:
                    warnings.append(f"Unverified: {r['claim']}")

    # Format final answer with sources
    formatted = format_answer_with_sources(
        generation["answer"],
        generation["claims"],
        aggregated["all_facts"],
        generation.get("inferences")
    )

    return {
        "query": query,
        "effective_query": effective_query if was_rewritten else None,
        "status": final_status,
        "answer": formatted["answer"],
        "sources": formatted["sources"],
        "inferences": generation.get("inferences", []),
        "gaps": generation["gaps"],
        "warnings": warnings,
        "steps": steps,
        "total_time_ms": round((time.time() - start_time) * 1000)
    }


@app.route("/api/query", methods=["POST"])
def process_query():
    """Process a query and return step-by-step results."""
    data = request.json
    query = data.get("query", "").strip()
    conversation = data.get("conversation", [])
    use_cache = data.get("use_cache", False)
    use_quotes = data.get("use_quotes", False)
    skip_verification = data.get("skip_verification", False)

    if not query:
        return jsonify({"error": "No query provided"}), 400

    overall_start = time.time()
    steps = []

    # Step 0: Query Rewriting (acronym expansion + multi-turn resolution)
    t0 = time.time()
    history = build_conversation_history(conversation)
    rewrite_result = rewrite_query_if_needed(history, query)
    effective_query = rewrite_result["rewritten_query"]
    was_rewritten = rewrite_result["was_rewritten"]

    rewrite_step = {
        "name": "Query Rewriting",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "original": query,
            "rewritten": effective_query,
            "was_rewritten": was_rewritten,
            "has_history": len(history) > 0
        },
        "status": "pass"
    }

    # If cache enabled, run cache lookup in parallel with pipeline
    if use_cache:
        with ThreadPoolExecutor(max_workers=2) as executor:
            cache_future = executor.submit(llm_cache_lookup, effective_query)
            pipeline_future = executor.submit(
                run_pipeline_steps, query, effective_query, was_rewritten, None, use_quotes, skip_verification
            )

            # Wait for first to complete
            done, pending = wait(
                [cache_future, pipeline_future],
                return_when=FIRST_COMPLETED
            )

            # Check if cache finished first and hit
            if cache_future in done:
                cache_result = cache_future.result()
                if cache_result["hit"]:
                    response = cache_result["response"].copy()
                    response["from_cache"] = True
                    response["matched_query"] = cache_result.get("matched_query")
                    response["total_time_ms"] = round((time.time() - overall_start) * 1000)
                    # Add cache step
                    response["steps"] = [rewrite_step, {
                        "name": "Cache Lookup",
                        "duration_ms": response["total_time_ms"],
                        "data": {
                            "hit": True,
                            "matched_query": cache_result.get("matched_query")
                        },
                        "status": "pass"
                    }]
                    return jsonify(response)

            # Cache miss - get pipeline result
            pipeline_result = pipeline_future.result()
            pipeline_result["steps"] = [rewrite_step] + pipeline_result.get("steps", [])
            pipeline_result["from_cache"] = False
            pipeline_result["total_time_ms"] = round((time.time() - overall_start) * 1000)

            # Add to cache if successful
            if pipeline_result.get("status") in ["answered", "partial"]:
                add_to_cache(effective_query, pipeline_result)

            return jsonify(pipeline_result)

    # No cache - run pipeline directly
    pipeline_result = run_pipeline_steps(query, effective_query, was_rewritten, None, use_quotes, skip_verification)
    pipeline_result["steps"] = [rewrite_step] + pipeline_result.get("steps", [])
    pipeline_result["from_cache"] = False
    pipeline_result["total_time_ms"] = round((time.time() - overall_start) * 1000)

    return jsonify(pipeline_result)


@app.route("/api/query/stream", methods=["POST"])
def process_query_stream():
    """Process a query and stream step-by-step results via SSE."""
    data = request.json
    query = data.get("query", "").strip()
    conversation = data.get("conversation", [])
    use_quotes = data.get("use_quotes", False)
    skip_verification = data.get("skip_verification", False)

    if not query:
        return jsonify({"error": "No query provided"}), 400

    def generate_steps():
        import json
        overall_start = time.time()

        # Step 0: Query Rewriting
        t0 = time.time()
        history = build_conversation_history(conversation)
        rewrite_result = rewrite_query_if_needed(history, query)
        effective_query = rewrite_result["rewritten_query"]
        was_rewritten = rewrite_result["was_rewritten"]

        rewrite_step = {
            "name": "Query Rewriting",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "original": query,
                "rewritten": effective_query,
                "was_rewritten": was_rewritten,
                "has_history": len(history) > 0
            },
            "status": "pass"
        }
        yield f"data: {json.dumps({'type': 'step', 'step': rewrite_step})}\n\n"

        # Step 1: Scope + Category
        t0 = time.time()
        scope_result = check_scope_and_categories(effective_query)
        categories = scope_result["categories"]
        scope_step = {
            "name": "Scope + Category",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "in_scope": scope_result["in_scope"],
                "reason": scope_result["reason"],
                "categories": categories
            },
            "status": "pass" if scope_result["in_scope"] else "fail"
        }
        yield f"data: {json.dumps({'type': 'step', 'step': scope_step})}\n\n"

        if not scope_result["in_scope"]:
            result = {
                "query": query,
                "effective_query": effective_query if was_rewritten else None,
                "status": "out_of_scope",
                "reason": scope_result["reason"],
                "suggested_followup": scope_result.get("suggested_followup"),
                "total_time_ms": round((time.time() - overall_start) * 1000)
            }
            yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"
            return

        # Step 2: Document Selection
        t0 = time.time()
        candidate_docs = get_documents_by_category(DOCUMENTS, categories)
        relevant_ids = select_relevant_documents(effective_query, candidate_docs)
        relevant_docs = [d for d in candidate_docs if d["doc_id"] in relevant_ids]
        select_step = {
            "name": "Document Selection",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "candidates": len(candidate_docs),
                "selected": len(relevant_docs),
                "documents": [{"title": d["title"], "doc_id": d["doc_id"]} for d in relevant_docs]
            },
            "status": "pass" if relevant_docs else "fail"
        }
        yield f"data: {json.dumps({'type': 'step', 'step': select_step})}\n\n"

        if not relevant_docs:
            result = {
                "query": query,
                "effective_query": effective_query if was_rewritten else None,
                "status": "insufficient_context",
                "reason": "No relevant documents found.",
                "total_time_ms": round((time.time() - overall_start) * 1000)
            }
            yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"
            return

        # Step 3: Extraction
        t0 = time.time()
        if use_quotes:
            extraction_results = extract_quotes_parallel(effective_query, relevant_docs)
            aggregated = aggregate_quotes(extraction_results)
            step_name = "Quote Extraction"
        else:
            extraction_results = extract_facts_parallel(effective_query, relevant_docs)
            aggregated = aggregate_facts(extraction_results)
            step_name = "Fact Extraction"
        extract_step = {
            "name": step_name,
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "docs_with_facts": aggregated["docs_with_facts"],
                "total_facts": aggregated["total_facts"],
                "facts": [
                    {
                        "fact": f["fact"],
                        "quote": f["quote"][:150] + "..." if len(f["quote"]) > 150 else f["quote"],
                        "source": f["title"]
                    }
                    for f in aggregated["all_facts"]
                ]
            },
            "status": "pass" if aggregated["total_facts"] > 0 else "fail"
        }
        yield f"data: {json.dumps({'type': 'step', 'step': extract_step})}\n\n"

        if aggregated["total_facts"] == 0:
            result = {
                "query": query,
                "effective_query": effective_query if was_rewritten else None,
                "status": "insufficient_context",
                "reason": "No relevant facts extracted from documents.",
                "total_time_ms": round((time.time() - overall_start) * 1000)
            }
            yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"
            return

        # Step 4: Answer Generation
        t0 = time.time()
        generation = generate_answer(effective_query, aggregated["all_facts"])
        gen_step = {
            "name": "Answer Generation",
            "duration_ms": round((time.time() - t0) * 1000),
            "data": {
                "answer": generation["answer"],
                "claims": generation["claims"],
                "inferences": generation.get("inferences", []),
                "gaps": generation["gaps"],
                "status": generation["status"]
            },
            "status": "pass" if generation["answer"] else "fail"
        }
        yield f"data: {json.dumps({'type': 'step', 'step': gen_step})}\n\n"

        if not generation["answer"]:
            result = {
                "query": query,
                "effective_query": effective_query if was_rewritten else None,
                "status": "insufficient_context",
                "reason": generation["gaps"] or "Could not generate answer.",
                "total_time_ms": round((time.time() - overall_start) * 1000)
            }
            yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"
            return

        # Step 5: Verification (optional)
        warnings = []
        if skip_verification:
            final_status = generation["status"]
            verify_step = {
                "name": "Claim Verification",
                "duration_ms": 0,
                "data": {"skipped": True},
                "status": "skipped"
            }
        else:
            t0 = time.time()
            verification = verify_all_claims(generation["claims"], aggregated["all_facts"])
            final_status = determine_final_status(generation["status"], verification)
            verify_step = {
                "name": "Claim Verification",
                "duration_ms": round((time.time() - t0) * 1000),
                "data": {
                    "supported": verification["supported_count"],
                    "total": verification["total_claims"],
                    "all_supported": verification["all_supported"],
                    "results": verification["results"]
                },
                "status": "pass" if verification["all_supported"] else "partial"
            }
            if not verification["all_supported"]:
                for r in verification["results"]:
                    if not r["supported"]:
                        warnings.append(f"Unverified: {r['claim']}")
        yield f"data: {json.dumps({'type': 'step', 'step': verify_step})}\n\n"

        # Format final answer
        formatted = format_answer_with_sources(
            generation["answer"],
            generation["claims"],
            aggregated["all_facts"],
            generation.get("inferences")
        )

        result = {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": final_status,
            "answer": formatted["answer"],
            "sources": formatted["sources"],
            "inferences": generation.get("inferences", []),
            "gaps": generation["gaps"],
            "warnings": warnings,
            "total_time_ms": round((time.time() - overall_start) * 1000)
        }
        yield f"data: {json.dumps({'type': 'done', 'result': result})}\n\n"

    return Response(
        generate_steps(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
            'Connection': 'keep-alive'
        }
    )


def run_graph_rag_pipeline(query, effective_query, was_rewritten, skip_verification=False):
    """Run the Graph-RAG pipeline and return result with steps."""
    steps = []
    start_time = time.time()

    if GRAPH_RETRIEVER is None:
        return {
            "query": query,
            "status": "error",
            "reason": "Knowledge graph not loaded. Run extract_entities and build_graph first.",
            "steps": [],
            "total_time_ms": 0
        }

    # Step 1: Scope + Category
    t0 = time.time()
    scope_result = check_scope_and_categories(effective_query)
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
            "effective_query": effective_query if was_rewritten else None,
            "status": "out_of_scope",
            "reason": scope_result["reason"],
            "suggested_followup": scope_result.get("suggested_followup"),
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 2: Graph Retrieval
    t0 = time.time()
    doc_ids, retrieval_debug = GRAPH_RETRIEVER.retrieve(
        effective_query, categories=categories, max_hops=2, max_docs=6
    )
    doc_map = {d["doc_id"]: d for d in DOCUMENTS}
    relevant_docs = [doc_map[did] for did in doc_ids if did in doc_map]
    steps.append({
        "name": "Graph Retrieval",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "query_entities": retrieval_debug.get("query_entities", []),
            "seed_entities": retrieval_debug.get("seed_entities", [])[:8],
            "selected": len(relevant_docs),
            "used_fallback": retrieval_debug.get("used_fallback", False),
            "documents": [{"title": d["title"], "doc_id": d["doc_id"]} for d in relevant_docs]
        },
        "status": "pass" if relevant_docs else "fail"
    })

    if not relevant_docs:
        return {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": "insufficient_context",
            "reason": "Graph traversal found no relevant documents.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 3: Fact Extraction
    t0 = time.time()
    extraction_results = extract_facts_parallel(effective_query, relevant_docs)
    aggregated = aggregate_facts(extraction_results)
    steps.append({
        "name": "Fact Extraction",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "docs_with_facts": aggregated["docs_with_facts"],
            "total_facts": aggregated["total_facts"],
            "facts": [
                {
                    "fact": f["fact"],
                    "quote": f["quote"][:150] + "..." if len(f["quote"]) > 150 else f["quote"],
                    "source": f["title"]
                }
                for f in aggregated["all_facts"]
            ]
        },
        "status": "pass" if aggregated["total_facts"] > 0 else "fail"
    })

    if aggregated["total_facts"] == 0:
        return {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": "insufficient_context",
            "reason": "No relevant facts extracted from documents.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 4: Answer Generation
    t0 = time.time()
    generation = generate_answer(effective_query, aggregated["all_facts"])
    steps.append({
        "name": "Answer Generation",
        "duration_ms": round((time.time() - t0) * 1000),
        "data": {
            "answer": generation["answer"],
            "claims": generation["claims"],
            "inferences": generation.get("inferences", []),
            "gaps": generation["gaps"],
            "status": generation["status"]
        },
        "status": "pass" if generation["answer"] else "fail"
    })

    if not generation["answer"]:
        return {
            "query": query,
            "effective_query": effective_query if was_rewritten else None,
            "status": "insufficient_context",
            "reason": generation["gaps"] or "Could not generate answer.",
            "steps": steps,
            "total_time_ms": round((time.time() - start_time) * 1000)
        }

    # Step 5: Verification (optional)
    warnings = []
    if skip_verification:
        final_status = generation["status"]
        steps.append({
            "name": "Claim Verification",
            "duration_ms": 0,
            "data": {"skipped": True},
            "status": "skipped"
        })
    else:
        t0 = time.time()
        verification = verify_all_claims(generation["claims"], aggregated["all_facts"])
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

    formatted = format_answer_with_sources(
        generation["answer"], generation["claims"], aggregated["all_facts"],
        generation.get("inferences")
    )

    return {
        "query": query,
        "effective_query": effective_query if was_rewritten else None,
        "status": final_status,
        "answer": formatted["answer"],
        "sources": formatted["sources"],
        "inferences": generation.get("inferences", []),
        "gaps": generation["gaps"],
        "warnings": warnings,
        "steps": steps,
        "total_time_ms": round((time.time() - start_time) * 1000)
    }


def run_v3_pipeline(query, effective_query, was_rewritten, skip_verification=True):
    """Run the V3 embedding pipeline and return result with steps."""
    result = v3_answer(
        query=effective_query,
        documents=DOCUMENTS,
        skip_verification=skip_verification
    )

    # Add effective_query info to match V2 response format
    result["query"] = query
    result["effective_query"] = effective_query if was_rewritten else None

    return result


def run_v3_light_pipeline(query, effective_query, was_rewritten, skip_verification=True):
    """Run the V3 Light pipeline (simple generation, no ARQ)."""
    result = v3_answer(
        query=effective_query,
        documents=DOCUMENTS,
        skip_verification=skip_verification,
        light_mode=True
    )

    result["query"] = query
    result["effective_query"] = effective_query if was_rewritten else None

    return result


@app.route("/api/compare-pipelines", methods=["POST"])
def compare_pipelines():
    """Run the same query through V2, Graph-RAG, and V3 pipelines in parallel."""
    data = request.json
    query = data.get("query", "").strip()
    conversation = data.get("conversation", [])
    skip_verification = data.get("skip_verification", False)
    pipelines = data.get("pipelines", ["v2", "graph_rag"])  # Default to original pair

    if not query:
        return jsonify({"error": "No query provided"}), 400

    overall_start = time.time()

    # Shared: Query rewriting
    history = build_conversation_history(conversation)
    rewrite_result = rewrite_query_if_needed(history, query)
    effective_query = rewrite_result["rewritten_query"]
    was_rewritten = rewrite_result["was_rewritten"]

    # Run selected pipelines in parallel
    results = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {}
        if "v2" in pipelines:
            futures["v2"] = executor.submit(
                run_pipeline_steps, query, effective_query, was_rewritten,
                None, False, skip_verification
            )
        if "graph_rag" in pipelines:
            futures["graph_rag"] = executor.submit(
                run_graph_rag_pipeline, query, effective_query, was_rewritten,
                skip_verification
            )
        if "v3" in pipelines:
            futures["v3"] = executor.submit(
                run_v3_pipeline, query, effective_query, was_rewritten,
                skip_verification
            )
        if "v3_light" in pipelines:
            futures["v3_light"] = executor.submit(
                run_v3_light_pipeline, query, effective_query, was_rewritten,
                skip_verification
            )

        for key, future in futures.items():
            results[key] = future.result()

    if "v2" in results:
        results["v2"]["pipeline"] = "V2 (LLM Selection)"
    if "graph_rag" in results:
        results["graph_rag"]["pipeline"] = "Graph-RAG"
    if "v3" in results:
        results["v3"]["pipeline"] = "V3 (Embeddings)"
    if "v3_light" in results:
        results["v3_light"]["pipeline"] = "V3 Light (Embeddings)"

    response = {
        "query": query,
        "effective_query": effective_query if was_rewritten else None,
        "total_time_ms": round((time.time() - overall_start) * 1000)
    }
    response.update(results)

    return jsonify(response)


@app.route("/api/compare", methods=["POST"])
def compare_models():
    """Run the same query through pipeline with two different models."""
    data = request.json
    query = data.get("query", "").strip()
    model_a = data.get("model_a", "ministral-14b")
    model_b = data.get("model_b", "llama-70b")
    conversation = data.get("conversation", [])
    use_quotes = data.get("use_quotes", False)
    skip_verification = data.get("skip_verification", False)

    if not query:
        return jsonify({"error": "No query provided"}), 400

    overall_start = time.time()

    # Query rewriting (shared)
    history = build_conversation_history(conversation)
    rewrite_result = rewrite_query_if_needed(history, query)
    effective_query = rewrite_result["rewritten_query"]
    was_rewritten = rewrite_result["was_rewritten"]

    # Run both pipelines in parallel
    def run_with_model(model_key):
        """Run pipeline with a specific model."""
        start = time.time()
        result = run_pipeline_steps(query, effective_query, was_rewritten, model=model_key, use_quotes=use_quotes, skip_verification=skip_verification)
        result["model"] = model_key
        result["model_name"] = AVAILABLE_MODELS.get(model_key, {}).get("name", model_key)
        result["total_time_ms"] = round((time.time() - start) * 1000)
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_a = executor.submit(run_with_model, model_a)
        future_b = executor.submit(run_with_model, model_b)

        result_a = future_a.result()
        result_b = future_b.result()

    return jsonify({
        "query": query,
        "effective_query": effective_query if was_rewritten else None,
        "model_a": result_a,
        "model_b": result_b,
        "total_time_ms": round((time.time() - overall_start) * 1000)
    })


@app.route("/api/eval-queries")
def get_eval_queries():
    """Return eval set queries for the dropdown."""
    eval_name = request.args.get("set", "test")
    filemap = {
        "test": "eval/test_eval_set.json",
        "dev": "eval/dev_eval_set.json",
    }
    filepath = filemap.get(eval_name)
    if not filepath or not Path(filepath).exists():
        return jsonify({"error": f"Eval set '{eval_name}' not found"}), 404

    with open(filepath) as f:
        eval_set = jsonlib.load(f)

    queries = []
    for entry in eval_set:
        queries.append({
            "id": entry["id"],
            "query": entry["query"],
            "category": entry.get("category", []),
            "difficulty": entry.get("difficulty", ""),
            "expected_status": entry.get("expected_status"),
            "golden_answer": entry.get("golden_answer"),
            "sources": entry.get("sources", []),
            "notes": entry.get("notes", ""),
            "trap_reason": entry.get("trap_reason"),
            "suggested_followup": entry.get("suggested_followup"),
        })
    return jsonify({"queries": queries, "set": eval_name})


@app.route("/api/eval-run", methods=["POST"])
def run_eval_query():
    """Run a single eval query through V3 and return result."""
    data = request.json
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "No query provided"}), 400

    result = v3_answer(query=query, documents=DOCUMENTS, skip_verification=True)
    result["query"] = query
    return jsonify(result)


@app.route("/eval")
def eval_page():
    return render_template("eval.html")


if __name__ == "__main__":
    app.run(debug=True, port=5001)
