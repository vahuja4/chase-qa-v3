import asyncio
import sys

import parlant.sdk as p

from src.v3.pipeline import answer
from src.v2.selector import load_documents

# Load documents once at import time
_documents = load_documents()


@p.tool
async def retrieve_and_generate(
    context: p.ToolContext,
    query: str,
) -> p.ToolResult:
    """Run the full V3 RAG pipeline: decompose query, hybrid retrieval,
    LLM reranking, and answer generation. Returns a comprehensive answer
    with source metadata.

    The answer returned here is the FULL answer. The journey controls
    how much of it to reveal per turn.
    """

    # Run synchronous V3 pipeline in a thread.
    # conversation_history=None skips internal rewriting — the
    # rewrite_query tool already handled that.
    result = await asyncio.to_thread(
        answer,
        query,
        _documents,
        conversation_history=None,
    )

    print(f"\n{'='*60}", flush=True)
    print(f"RAG QUERY: {query}", flush=True)
    print(f"STATUS: {result['status']}", flush=True)
    print(f"SOURCES: {[s['doc_id'] for s in result.get('sources', [])]}", flush=True)
    print(f"FULL ANSWER:\n{result.get('answer', '')}", flush=True)
    print(f"{'='*60}\n", flush=True)
    sys.stdout.flush()

    # Pipeline returned out-of-scope or needs-clarification
    if result["status"] != "answered":
        return p.ToolResult(data={
            "full_answer": result.get("answer") or result.get("clarifying_question", ""),
            "status": result["status"],
            "source_docs": [],
        })

    return p.ToolResult(data={
        "full_answer": result["answer"],
        "status": result["status"],
        "source_docs": [s["doc_id"] for s in result.get("sources", [])],
    })
