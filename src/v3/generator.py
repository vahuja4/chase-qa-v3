"""
Answer Generation for V3 Pipeline (ARQ)

Generates answers directly from retrieved documents using ARQ
(Attentive Reasoning Queries) — the same structured output approach as V2.
Produces claims, inferences, and gaps for verifiable answers.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


CLARIFICATION_PROMPT = """You are a helpful financial education assistant for Chase Bank.

The user asked a vague question and our document search couldn't find a strong match.
Your job is to ask a SHORT clarifying question (1-2 sentences) that helps narrow down
what the user needs.

RULES:
1. Acknowledge what the user said — don't ignore their words
2. Suggest 2-3 specific topics you CAN help with based on the candidate documents
3. Keep it conversational and friendly — not robotic
4. Do NOT answer the question — just ask for clarification
5. Do NOT mention "documents", "search", "database", or any internal system details

Respond with JSON:
{
  "clarifying_question": "Your question here",
  "suggested_topics": ["topic1", "topic2"]
}"""


GENERATION_PROMPT = """You are a helpful financial education assistant for Chase Bank.

Generate a clear, accurate answer using ONLY the provided documents.

CRITICAL RULES:
1. Use ONLY information from the provided documents — NO outside knowledge
2. Cite documents by index [0], [1], etc.
3. Distinguish between CLAIMS (directly stated in documents) and INFERENCES (logical implications)
4. When making an inference, explicitly acknowledge it in your answer using phrases like:
   - "While not explicitly stated, this suggests..."
   - "The sources don't specifically address X, but based on [doc], it's reasonable to..."
   - "Although not directly mentioned..."
5. Be CONCISE — 3-5 sentences for the answer
6. Use a helpful, educational tone
7. IMPORTANT — INCLUDE EXCEPTIONS AND CONDITIONS: If a document lists cases where something
   is OK, exceptions to a rule, or "however/but" qualifications, you MUST include them.
   Do NOT give a one-sided answer when the document presents both sides. For example, if a
   document says "X can be risky, but it's fine if A, B, or C", include BOTH the risk AND
   the exceptions. Present the full picture.

Respond with COMPACT JSON (no unnecessary nesting):
{
  "answer": "Your answer with citations [0], [1]. Mark inferences explicitly. Include exceptions if present.",
  "claims": [
    {"claim": "Statement directly supported by document", "fact_index": 0}
  ],
  "inferences": [
    {"inference": "Logical implication not directly stated", "based_on": "brief reasoning", "fact_indices": [1, 3]}
  ],
  "gaps": "One sentence about missing info, or null"
}

IMPORTANT:
- "claims" = statements the documents directly make (verifiable)
- "inferences" = logical conclusions you drew from documents (acknowledged in answer)
- "fact_index" in claims refers to the document index [0], [1], etc.
- If the query asks something documents don't directly address, use inferences with acknowledgment rather than stating it as fact"""

MAX_DOCS = 6
MAX_DOC_CHARS = 3000  # Limit per doc to keep prompt manageable


def generate_answer(query: str, documents: list, model: str = None) -> dict:
    """
    Generate answer from documents using ARQ structured output.

    Args:
        query: User's question
        documents: List of doc dicts with 'title', 'text', 'doc_id'
        model: Optional model key to use

    Returns:
        {
            "answer": str,
            "claims": [{"claim": str, "fact_index": int}, ...],
            "inferences": [{"inference": str, "based_on": str, "fact_indices": [int]}, ...],
            "sources": [{"title": str, "doc_id": str}, ...],
            "gaps": str or None,
            "status": "answered" | "partial" | "insufficient_context"
        }
    """
    if not documents:
        return {
            "answer": None,
            "claims": [],
            "inferences": [],
            "sources": [],
            "status": "insufficient_context",
            "gaps": "No relevant documents found."
        }

    # Limit documents
    docs = documents[:MAX_DOCS]

    # Format documents for the prompt
    docs_text = ""
    for i, doc in enumerate(docs):
        text = doc["text"]
        if len(text) > MAX_DOC_CHARS:
            text = text[:MAX_DOC_CHARS] + "..."
        docs_text += f"\n[{i}] Title: {doc['title']}\n{text}\n"

    user_content = f"""Question: {query}

Available Documents:
{docs_text}

Generate an answer using only these documents. Cite documents by index [0], [1], etc."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": GENERATION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=1500,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON from response — handle markdown fences
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Clean newlines inside JSON string values
        def clean_json_string(match):
            s = match.group(0)
            return s.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        parsed = json.loads(text)

        answer = parsed.get("answer", "")
        claims = parsed.get("claims", [])
        inferences = parsed.get("inferences", [])
        gaps_raw = parsed.get("gaps")

        # Normalize gaps to string or None.
        # Ministral returns gaps in inconsistent formats: string, list, dict, or null.
        # We normalize all of them to a single string (or None).
        if gaps_raw is None:
            gaps = None
        elif isinstance(gaps_raw, str):
            gaps = gaps_raw if gaps_raw else None
        elif isinstance(gaps_raw, dict):
            # e.g. {"specific_loan_type_requirements": "...", "investor_requirements": "..."}
            # → "specific_loan_type_requirements: ...; investor_requirements: ..."
            gap_texts = [f"{k}: {v}" for k, v in gaps_raw.items() if v]
            gaps = "; ".join(gap_texts) if gap_texts else None
        elif isinstance(gaps_raw, list):
            gap_texts = []
            for g in gaps_raw:
                if isinstance(g, dict):
                    # e.g. [{"gap": "missing info"}] or [{"specific_requirements": "..."}]
                    if "gap" in g:
                        gap_texts.append(g["gap"])
                    else:
                        gap_texts.extend(f"{k}: {v}" for k, v in g.items() if v)
                else:
                    gap_texts.append(str(g))
            gaps = "; ".join(gap_texts) if gap_texts else None
        else:
            gaps = str(gaps_raw) if gaps_raw else None

        # Build sources from claims, inferences, and answer citations
        source_indices = set()

        for claim in claims:
            idx = claim.get("fact_index")
            if isinstance(idx, list):
                for i in idx:
                    if i is not None and i < len(docs):
                        source_indices.add(i)
            elif idx is not None and idx < len(docs):
                source_indices.add(idx)

        if inferences:
            for inf in inferences:
                for idx in inf.get("fact_indices", []):
                    if idx is not None and idx < len(docs):
                        source_indices.add(idx)

        # Also parse [N] citations from answer text
        if answer:
            for match_str in re.findall(r'\[(\d+)\]', answer):
                idx = int(match_str)
                if idx < len(docs):
                    source_indices.add(idx)

        sources = []
        seen_docs = set()
        for idx in sorted(source_indices):
            doc = docs[idx]
            doc_id = doc["doc_id"]
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                sources.append({
                    "title": doc["title"],
                    "doc_id": doc_id
                })

        # Determine status
        if not answer:
            status = "insufficient_context"
        elif gaps or inferences:
            status = "partial"
        else:
            status = "answered"

        return {
            "answer": answer,
            "claims": claims,
            "inferences": inferences,
            "sources": sources,
            "gaps": gaps,
            "status": status
        }
    except Exception as e:
        return {
            "answer": None,
            "claims": [],
            "inferences": [],
            "sources": [],
            "status": "insufficient_context",
            "gaps": f"Error generating response: {str(e)}"
        }


def generate_clarification(query: str, candidate_docs: list, model: str = None) -> dict:
    """
    Generate a clarifying question when retrieval confidence is low.

    Called instead of generate_answer() when no document strongly matches
    the user's query. Uses the top candidate doc titles to suggest specific
    topics the user might be asking about, so the clarification feels
    grounded rather than generic.

    Args:
        query: User's original question
        candidate_docs: Top docs from retrieval (weak matches, used for topic hints)
        model: Optional model key

    Returns:
        {
            "clarifying_question": str,
            "suggested_topics": [str, ...],
            "status": "needs_clarification"
        }
    """
    # Give the LLM the candidate doc titles so it can suggest relevant topics.
    # We only send titles (not full text) to keep the prompt small and fast.
    doc_titles = [doc["title"] for doc in candidate_docs[:4]]
    titles_text = "\n".join(f"- {t}" for t in doc_titles)

    user_content = f"""User's question: "{query}"

Topics we have content about (based on closest matches):
{titles_text}

Ask a short clarifying question to understand what the user needs."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": CLARIFICATION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=300,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Handle markdown fences (Ministral quirk)
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        parsed = json.loads(text)
        return {
            "clarifying_question": parsed.get("clarifying_question", "Could you tell me more about what you're looking for?"),
            "suggested_topics": parsed.get("suggested_topics", doc_titles[:3]),
            "status": "needs_clarification"
        }
    except Exception:
        # Fallback: use a generic clarification with doc-title-based suggestions
        return {
            "clarifying_question": "I'd like to help! Could you tell me a bit more about what you're looking for?",
            "suggested_topics": doc_titles[:3],
            "status": "needs_clarification"
        }
