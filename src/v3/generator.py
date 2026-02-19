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
from v3.few_shot_examples import (
    get_examples_for_type, format_examples_block, TYPE_HINTS
)


CLARIFICATION_PROMPT = """You are a helpful financial education assistant for Chase Bank.

The user's query is too broad to answer directly. Your job is to ask a SHORT clarifying
question (1-2 sentences) that helps narrow down what they need.

Here are the topics we can help with, organized by category:

AUTO: EV charging times, EV winter performance, investing in EVs, average car payments,
buying car before house, buying car with bad credit, first-time car buying, buying rental cars,
same-day car purchase, car titles, pre-purchase inspections, car brokers, dealerships, best time to buy

BANKING: APY vs interest rate, compound interest, budgeting (short/long term, household, bills),
cash management, helping others manage finances, cashing checks without bank account, money orders,
bank scams, safe deposit boxes, joint high-yield savings, full-service banks

CREDIT CARDS: Credit score guides (300-600 range), bad credit and employment, utility payments
and credit scores, first credit card tips, international travel with cards, gas pump safety/skimmers,
credit monitoring vs identity monitoring, Chase Credit Journey, merchant offers/deals

MORTGAGE: Mortgage basics, 20-year fixed, 15/15 ARM, escrow refunds, mortgage notes, closing timeline,
adding/removing names on mortgage, PMI removal, buying out of state, property lines, competitive market tips,
property tax escrow vs direct payment, VA seller concessions, amortized loans, zoning

RULES:
1. Acknowledge what the user said — don't ignore their words
2. Suggest 2-3 specific topics from the list above that are most relevant to their query
3. Keep it conversational and friendly — not robotic
4. Do NOT answer the question — just ask for clarification
5. Do NOT mention "documents", "search", "database", or any internal system details
6. Frame suggestions as things you can help with, e.g. "I can help with X, Y, or Z — which interests you?"

Respond with JSON:
{
  "clarifying_question": "Your question here",
  "suggested_topics": ["topic1", "topic2", "topic3"]
}"""


GENERATION_PROMPT_TEMPLATE = """You are a helpful financial education assistant for Chase Bank.

Generate a thorough, accurate answer using ONLY the provided documents.

CRITICAL RULES:
1. Use ONLY information from the provided documents — NO outside knowledge
2. Cite documents by index [0], [1], etc.
3. Distinguish between CLAIMS (directly stated in documents) and INFERENCES (logical implications)
4. When making an inference, explicitly acknowledge it (e.g., "While not explicitly stated...")
5. Be THOROUGH — extract and include:
   - Specific numbers, percentages, and thresholds (e.g., "43% DTI", "80% LTV", "$1,000 limit")
   - Names of regulations, agencies, or programs (e.g., "FCRA", "CFPB", "Fannie Mae")
   - Conditions, exceptions, and qualifications ("however", "unless", "except when")
   - Step-by-step processes when documents describe them
   - Both sides when documents present pros/cons or tradeoffs
6. DOCUMENT PRIORITY: Documents are ordered by relevance. Extract ALL details from the
   first 1-2 documents before moving to later ones. The top documents contain the most
   important information — read them thoroughly and do not skip any specific facts, numbers,
   or processes they describe.
7. Aim for 5-12 sentences — cover the question fully without unnecessary padding
8. Use a helpful, educational tone
9. INCLUDE EXCEPTIONS AND CONDITIONS: If a document lists cases where something
   is OK, exceptions to a rule, or "however/but" qualifications, you MUST include them.
   Do NOT give a one-sided answer when the document presents both sides.

{examples_block}

Respond with COMPACT JSON (no unnecessary nesting):
{{
  "answer": "Your thorough answer with citations [0], [1]. Include specific numbers, thresholds, and regulatory details from documents.",
  "claims": [
    {{"claim": "Statement directly supported by document", "fact_index": 0}}
  ],
  "inferences": [
    {{"inference": "Logical implication not directly stated", "based_on": "brief reasoning", "fact_indices": [1, 3]}}
  ],
  "gaps": "One sentence about missing info, or null"
}}

IMPORTANT:
- "claims" = statements the documents directly make (verifiable)
- "inferences" = logical conclusions you drew from documents (acknowledged in answer)
- "fact_index" in claims refers to the document index [0], [1], etc.
- If the query asks something documents don't directly address, use inferences with acknowledgment rather than stating it as fact"""

GENERATION_PROMPT_LIGHT = """You are a helpful financial education assistant for Chase Bank.

Answer the user's question concisely using ONLY the provided documents.

RULES:
1. Use ONLY information from the provided documents — NO outside knowledge
2. Cite documents by index [0], [1], etc.
3. Be concise — 2-4 sentences for the answer
4. Use a helpful, educational tone
5. If documents list exceptions or qualifications, include them

First identify 2-3 key facts from the documents that support your answer,
then write the answer grounded in those facts.

Respond with JSON:
{
  "key_facts": [
    {"fact": "Statement from document", "doc": 0},
    {"fact": "Another key statement", "doc": 2}
  ],
  "answer": "Your concise answer with [0], [2] citations."
}"""

MAX_DOCS = 6
MAX_DOC_CHARS = 4000  # Safety cap per doc — chunks are ~2000 chars so this rarely triggers


def _parse_json_robust(text: str) -> dict:
    """Parse JSON with repair for common Ministral formatting issues.

    Handles: control chars in strings, unterminated strings, trailing commas.
    """
    # First try: strict=False handles control chars in strings
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass

    # Repair: fix unterminated strings by closing them before } or ]
    # Pattern: opening " followed by content, then } or ] without closing "
    repaired = re.sub(r'"([^"]*)\s*$', r'"\1"', text)  # close string at end of text
    # Ensure the JSON object is closed
    if repaired.rstrip()[-1] not in ('}', ']'):
        repaired = repaired.rstrip() + '}'
    # Remove trailing commas before } or ]
    repaired = re.sub(r',\s*([}\]])', r'\1', repaired)
    try:
        return json.loads(repaired, strict=False)
    except json.JSONDecodeError:
        pass

    # Last resort: extract just the answer field with regex
    answer_match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
    if answer_match:
        return {"answer": answer_match.group(1), "claims": [], "inferences": [], "gaps": None}

    raise json.JSONDecodeError("Could not repair JSON", text, 0)


def generate_answer(query: str, documents: list, model: str = None,
                    sub_queries: list = None, query_type: str = None) -> dict:
    """
    Generate answer from documents using ARQ structured output.

    Args:
        query: User's question
        documents: List of doc dicts with 'title', 'text', 'doc_id'
        model: Optional model key to use
        sub_queries: Optional list of decomposed sub-queries for multi-hop coverage
        query_type: Pre-classified query type for few-shot selection.
                    If None, classified automatically from query + sub_queries.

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

    # Default to "definition" if no query_type provided
    if query_type is None:
        query_type = "definition"

    # Build system prompt with type-specific examples
    examples = get_examples_for_type(query_type)
    examples_block = format_examples_block(examples)
    system_prompt = GENERATION_PROMPT_TEMPLATE.format(examples_block=examples_block)

    # Limit documents
    docs = documents[:MAX_DOCS]

    # Format documents for the prompt
    docs_text = ""
    for i, doc in enumerate(docs):
        text = doc["text"]
        if len(text) > MAX_DOC_CHARS:
            text = text[:MAX_DOC_CHARS] + "..."
        docs_text += f"\n[{i}] Title: {doc['title']}\n{text}\n"

    # Add sub-query hints for multi-hop coverage
    sub_query_hint = ""
    if sub_queries and len(sub_queries) > 1:
        sq_list = "\n".join(f"  - {sq}" for sq in sub_queries)
        sub_query_hint = f"\n\nThis question has multiple aspects. Make sure your answer addresses each:\n{sq_list}"

    # Type-specific extraction hint
    type_hint = TYPE_HINTS.get(query_type, TYPE_HINTS["definition"])

    user_content = f"""Question: {query}{sub_query_hint}

Available Documents:
{docs_text}

Generate a thorough answer using only these documents. Include specific numbers and details. Cite by index [0], [1], etc.

{type_hint}"""

    result = chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        max_tokens=2000,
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

        # Fix Ministral quirks with null values:
        # "null" (string) or "null (unterminated) → null (JSON null)
        text = re.sub(r':\s*"null"\s*([,}\]])', r': null\1', text)
        text = re.sub(r':\s*"null\s*([}\]])', r': null\1', text)

        parsed = _parse_json_robust(text)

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


def generate_answer_light(query: str, documents: list, model: str = None) -> dict:
    """
    Generate a concise answer with lightweight reasoning (key_facts + answer).

    Same retrieval + reranking as full V3, but uses a simpler generation prompt
    that asks for 2-3 key facts and a grounded answer — no inferences or gaps.
    Faster than full ARQ (~3-4s vs ~8-9s).

    Returns the same dict shape as generate_answer for compatibility.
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

    docs = documents[:MAX_DOCS]

    # Format documents (same as generate_answer)
    docs_text = ""
    for i, doc in enumerate(docs):
        text = doc["text"]
        if len(text) > MAX_DOC_CHARS:
            text = text[:MAX_DOC_CHARS] + "..."
        docs_text += f"\n[{i}] Title: {doc['title']}\n{text}\n"

    user_content = f"""Question: {query}

Available Documents:
{docs_text}

Identify 2-3 key facts, then answer concisely using only these documents. Cite by index [0], [1], etc."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": GENERATION_PROMPT_LIGHT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=800,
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

        # Fix Ministral null quirks
        text = re.sub(r':\s*"null"\s*([,}\]])', r': null\1', text)
        text = re.sub(r':\s*"null\s*([}\]])', r': null\1', text)

        parsed = _parse_json_robust(text)

        answer = parsed.get("answer", "")
        key_facts = parsed.get("key_facts", [])

        # Convert key_facts to claims format for compatibility
        claims = []
        for kf in key_facts:
            fact_text = kf.get("fact", "") if isinstance(kf, dict) else str(kf)
            doc_idx = kf.get("doc", 0) if isinstance(kf, dict) else 0
            claims.append({"claim": fact_text, "fact_index": doc_idx})

        # Parse [N] citations from answer text + key_facts doc indices
        source_indices = set()
        if answer:
            for match_str in re.findall(r'\[(\d+)\]', answer):
                idx = int(match_str)
                if idx < len(docs):
                    source_indices.add(idx)
        for kf in key_facts:
            if isinstance(kf, dict):
                idx = kf.get("doc")
                if idx is not None and idx < len(docs):
                    source_indices.add(idx)

        sources = []
        seen_docs = set()
        for idx in sorted(source_indices):
            doc = docs[idx]
            doc_id = doc["doc_id"]
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                sources.append({"title": doc["title"], "doc_id": doc_id})

        status = "answered" if answer else "insufficient_context"

        return {
            "answer": answer,
            "claims": claims,
            "inferences": [],
            "sources": sources,
            "gaps": None,
            "status": status
        }
    except Exception as e:
        # Fallback: treat entire response as plain text answer
        answer = result.strip()
        source_indices = set()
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
                sources.append({"title": doc["title"], "doc_id": doc_id})

        return {
            "answer": answer,
            "claims": [],
            "inferences": [],
            "sources": sources,
            "gaps": None,
            "status": "answered" if answer else "insufficient_context"
        }


SYNTHESIS_PROMPT = """You are a helpful financial education assistant for Chase Bank.

You have focused sub-answers to different aspects of a compound question.
Synthesize them into ONE unified, coherent response.

RULES:
1. Combine all sub-answers into a natural, flowing response
2. Remove redundancies — don't repeat the same fact from different sub-answers
3. Preserve ALL specific numbers, thresholds, and details
4. Re-number document citations sequentially [0], [1], [2] based on combined doc list
5. If sub-answers contradict, note the discrepancy

Respond with JSON:
{"answer": "Unified answer with [0], [1] citations",
 "claims": [{"claim": "...", "fact_index": 0}],
 "inferences": [{"inference": "...", "based_on": "...", "fact_indices": [0,1]}],
 "gaps": "Missing info or null"}"""


def synthesize_answers(query: str, sub_answers: list, model: str = None) -> dict:
    """Combine sub-answers into unified response for map-reduce strategy.

    Args:
        query: Original compound user question
        sub_answers: List of dicts, each with keys:
            - sub_query: str
            - answer: str
            - sources: list of {"title", "doc_id"}
        model: Optional model key

    Returns:
        Same shape as generate_answer():
        {"answer", "claims", "inferences", "sources", "gaps", "status"}
    """
    if not sub_answers:
        return {
            "answer": None, "claims": [], "inferences": [],
            "sources": [], "status": "insufficient_context",
            "gaps": "No sub-answers to synthesize."
        }

    # Build combined document list (dedup by doc_id, preserve order)
    all_sources = []
    seen_doc_ids = set()
    for sa in sub_answers:
        for src in sa.get("sources", []):
            if src["doc_id"] not in seen_doc_ids:
                seen_doc_ids.add(src["doc_id"])
                all_sources.append(src)

    # Format sub-answers for the synthesis prompt
    parts = []
    for i, sa in enumerate(sub_answers):
        src_labels = ", ".join(s["doc_id"] for s in sa.get("sources", []))
        parts.append(
            f'Sub-answer {i+1} (for: "{sa["sub_query"]}"): '
            f'{sa["answer"]} [Sources: {src_labels}]'
        )

    doc_list = "\n".join(
        f"[{i}] {s['title']}" for i, s in enumerate(all_sources)
    )

    user_content = f"""Original question: {query}

{chr(10).join(parts)}

Combined document list:
{doc_list}

Synthesize using the combined numbering."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": SYNTHESIS_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=2000,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON — handle markdown fences
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Fix Ministral null quirks
        text = re.sub(r':\s*"null"\s*([,}\]])', r': null\1', text)
        text = re.sub(r':\s*"null\s*([}\]])', r': null\1', text)

        parsed = _parse_json_robust(text)

        answer = parsed.get("answer", "")
        claims = parsed.get("claims", [])
        inferences = parsed.get("inferences", [])
        gaps_raw = parsed.get("gaps")
        gaps = gaps_raw if isinstance(gaps_raw, str) and gaps_raw else None

        # Remap source indices to combined doc list
        source_indices = set()
        for claim in claims:
            idx = claim.get("fact_index")
            if isinstance(idx, list):
                for i in idx:
                    if i is not None and i < len(all_sources):
                        source_indices.add(i)
            elif idx is not None and idx < len(all_sources):
                source_indices.add(idx)
        for inf in inferences:
            for idx in inf.get("fact_indices", []):
                if idx is not None and idx < len(all_sources):
                    source_indices.add(idx)
        if answer:
            for match_str in re.findall(r'\[(\d+)\]', answer):
                idx = int(match_str)
                if idx < len(all_sources):
                    source_indices.add(idx)

        sources = [all_sources[i] for i in sorted(source_indices)]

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
        # Fallback: concatenate sub-answers
        combined = " ".join(sa.get("answer", "") for sa in sub_answers if sa.get("answer"))
        return {
            "answer": combined or None,
            "claims": [],
            "inferences": [],
            "sources": all_sources,
            "gaps": f"Synthesis failed: {str(e)}",
            "status": "partial" if combined else "insufficient_context"
        }


def generate_clarification(query: str, categories: list = None, model: str = None) -> dict:
    """
    Generate a clarifying question when the query is too vague.

    Called instead of generate_answer() when the vague detector flags the query
    or when reranker confidence is low. The prompt contains the full corpus topic
    list so it can suggest relevant, specific topics.

    Args:
        query: User's original question
        categories: Detected categories from scope check (used to focus suggestions)
        model: Optional model key

    Returns:
        {
            "clarifying_question": str,
            "suggested_topics": [str, ...],
            "status": "needs_clarification"
        }
    """
    category_hint = ""
    if categories:
        category_hint = f"\nThe user's query seems related to: {', '.join(categories)}. Focus your suggestions on those categories."

    user_content = f"""User's question: "{query}"{category_hint}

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

        # Strip control characters inside JSON string values
        text = re.sub(r'"[^"]*"', lambda m: re.sub(r'[\x00-\x1f]', ' ', m.group(0)), text)

        parsed = json.loads(text, strict=False)
        return {
            "clarifying_question": parsed.get("clarifying_question", "Could you tell me more about what you're looking for?"),
            "suggested_topics": parsed.get("suggested_topics", categories or []),
            "status": "needs_clarification"
        }
    except Exception:
        # Fallback: use a generic clarification
        return {
            "clarifying_question": "I'd like to help! Could you tell me a bit more about what you're looking for?",
            "suggested_topics": categories or [],
            "status": "needs_clarification"
        }
