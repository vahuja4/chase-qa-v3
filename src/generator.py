"""
Response Generator for Chase Education Q&A

Generates grounded answers with verifiable citations using sentence IDs.
"""

import json
import re

from llm_client import chat_completion, claude_completion

GENERATOR_SYSTEM_PROMPT = """You are an educational assistant for Chase Bank financial topics. Generate accurate, grounded answers with citations.

GROUNDING RULES:
1. Each sentence in the documents has an ID like [D0-S1] (Document 0, Sentence 1)
2. When you make a claim, cite the sentence ID that supports it
3. State facts that are clearly supported by the documents - direct quotes or reasonable paraphrases
4. You MAY combine related information from multiple sentences to give a complete answer
5. Do NOT invent specific numbers, percentages, or thresholds not in the documents
6. PREFER ANSWERING over refusing. If documents contain relevant information, USE IT even if partial
7. For comparison questions: answer what you CAN from the documents, note what's not covered
8. Only respond with "insufficient" if the documents truly contain NOTHING relevant
9. Never provide personalized recommendations

IMPORTANT: Be helpful! If the user asks about Topic A vs Topic B and you only have info on Topic A, explain Topic A and note that Topic B isn't covered in these materials.

OUTPUT FORMAT — respond with ONLY valid JSON (no newlines inside string values):

For sufficient information:
{
    "status": "sufficient",
    "answer": "Your educational answer here on a single line.",
    "citations": [
        {
            "claim": "The claim you are making",
            "sentence_id": "D0-S1"
        }
    ]
}

For insufficient information (use sparingly - only when documents have NOTHING relevant):
{
    "status": "insufficient",
    "reason": "Explain what specific information is missing."
}"""


# =============================================================================
# Helper: Split text into sentences with IDs
# =============================================================================

def split_into_sentences(text: str) -> list:
    """Split text into sentences."""
    # Split on sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Filter out very short or empty sentences
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def format_documents_with_sentence_ids(chunks: list) -> tuple:
    """
    Format documents with sentence IDs for the LLM.

    Returns:
        (formatted_text, sentence_map)
        sentence_map: {"D0-S1": {"text": "...", "doc_index": 0, "chunk": {...}}, ...}
    """
    formatted_parts = []
    sentence_map = {}

    for doc_idx, result in enumerate(chunks):
        chunk = result["chunk"]
        title = chunk["title"]
        text = chunk["text"]

        sentences = split_into_sentences(text)

        doc_text = f"\n[Document {doc_idx}] {title}\n"
        for sent_idx, sentence in enumerate(sentences):
            sent_id = f"D{doc_idx}-S{sent_idx}"
            doc_text += f"[{sent_id}] {sentence}\n"
            sentence_map[sent_id] = {
                "text": sentence,
                "doc_index": doc_idx,
                "chunk": chunk
            }

        formatted_parts.append(doc_text)

    return "\n".join(formatted_parts), sentence_map


# =============================================================================
# Part 1: Generate Answer with Citations (LLM CALL)
# =============================================================================

def generate_answer_with_citations(
    query: str,
    chunks: list,
    extracted_facts: list = None,
    known_gaps: list = None
) -> tuple:
    """
    Generate an answer with citations using LLM.

    Args:
        query: User's question
        chunks: Retrieved chunks
        extracted_facts: Optional list of pre-extracted facts from chunk reader
            [{"chunk_id": str, "fact": str, "quote": str}, ...]
        known_gaps: Optional list of identified information gaps

    Returns:
        (llm_output_string, sentence_map)
    """
    docs_text, sentence_map = format_documents_with_sentence_ids(chunks)

    # Build the user prompt
    user_prompt = f"""Documents with sentence IDs:
{docs_text}

User Question: {query}"""

    # Add extracted facts as hints if provided (from agentic path)
    if extracted_facts and len(extracted_facts) > 0:
        facts_text = "\n".join(f"- {f['fact']}" for f in extracted_facts[:10])
        user_prompt += f"""

PRE-EXTRACTED FACTS (use as hints, but cite original sentence IDs above):
{facts_text}"""

    # Add known gaps if provided
    if known_gaps and len(known_gaps) > 0:
        gaps_text = "\n".join(f"- {gap}" for gap in known_gaps[:5])
        user_prompt += f"""

KNOWN INFORMATION GAPS (acknowledge if relevant):
{gaps_text}"""

    user_prompt += """

Generate a response citing sentence IDs (e.g., D0-S1) for each claim."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=1000,
        temperature=0
    )

    return result, sentence_map


# =============================================================================
# Part 2: Parse LLM Response (PYTHON — no LLM)
# =============================================================================

def parse_llm_response(llm_output: str) -> dict:
    """Parse LLM output as JSON with error handling."""
    text = llm_output.strip()

    # Remove markdown code fences
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)

    # Extract JSON
    json_match = re.search(r'\{[\s\S]*\}', text)
    if json_match:
        text = json_match.group()

    # Remove trailing commas
    text = re.sub(r',(\s*[}\]])', r'\1', text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # LLM sometimes outputs literal newlines inside JSON strings
        # Try to fix by escaping newlines within quoted strings
        def escape_newlines_in_strings(match):
            s = match.group(0)
            # Replace actual newlines with escaped newlines inside the string
            inner = s[1:-1]  # Remove quotes
            inner = inner.replace('\n', '\\n').replace('\r', '\\r')
            return '"' + inner + '"'

        # Match JSON string values (simplified - handles most cases)
        fixed_text = re.sub(r'"[^"]*"', escape_newlines_in_strings, text)

        try:
            return json.loads(fixed_text)
        except json.JSONDecodeError:
            return {"parse_error": True, "raw": llm_output}


# =============================================================================
# Part 3: Verify Citations Against Sentence Map (PYTHON — no LLM)
# =============================================================================

def verify_citations(parsed_response: dict, sentence_map: dict, chunks: list) -> dict:
    """
    Verify that cited sentence IDs exist in the sentence map.

    Returns:
        {
            "verified_citations": [...with resolved sentences...],
            "unverified_citations": [...],
            "low_confidence_warnings": [...]
        }
    """
    verified = []
    unverified = []
    warnings = []

    citations = parsed_response.get("citations", [])

    for citation in citations:
        sentence_id = citation.get("sentence_id", "")
        claim = citation.get("claim", "")

        if sentence_id in sentence_map:
            sent_info = sentence_map[sentence_id]
            verified.append({
                "claim": claim,
                "sentence_id": sentence_id,
                "source_sentence": sent_info["text"],
                "doc_index": sent_info["doc_index"],
                "chunk": sent_info["chunk"]
            })
        else:
            unverified.append(citation)
            warnings.append(f"Unverified claim (invalid sentence ID {sentence_id}): {claim}")

    return {
        "verified_citations": verified,
        "unverified_citations": unverified,
        "low_confidence_warnings": warnings
    }


# =============================================================================
# Part 3b: Verify Faithfulness of Claims (LLM CALL)
# =============================================================================

FAITHFULNESS_SYSTEM_PROMPT = """You are a fact-checking assistant. Your job is to verify if claims are supported by source sentences.

For each claim-source pair, determine if the claim is FAITHFUL to the source:
- SUPPORTED: The claim accurately reflects what the source says. This includes:
  - Direct quotes or close paraphrases
  - Reasonable restatements that preserve the meaning
  - Logical conclusions directly implied by the source
- NOT_SUPPORTED: The claim contradicts the source, invents specific numbers not present, or makes claims the source doesn't support

Be REASONABLE, not overly strict. If the source explains a concept and the claim restates it in different words with the same meaning, that IS supported. Only reject claims that genuinely contradict or go beyond what the source says.

Example - SUPPORTED:
- Source: "APY incorporates the effect of compounding"
- Claim: "APY includes compound interest in its calculation" ← This IS supported (same meaning, different words)

Example - NOT SUPPORTED:
- Source: "at least 620 credit score"
- Claim: "600 credit score" ← NOT supported (wrong number)

OUTPUT FORMAT — respond with ONLY valid JSON:
{
    "results": [
        {
            "claim_index": 0,
            "supported": true,
            "reason": "Claim accurately paraphrases the source"
        },
        {
            "claim_index": 1,
            "supported": false,
            "reason": "Source says 620, claim says 600"
        }
    ]
}"""


def verify_faithfulness(verified_citations: list) -> dict:
    """
    Verify that each claim is actually supported by its cited sentence.

    Args:
        verified_citations: List of citations with claims and source sentences

    Returns:
        {
            "faithful": [...],
            "unfaithful": [...],
            "warnings": [...]
        }
    """
    if not verified_citations:
        return {"faithful": [], "unfaithful": [], "warnings": []}

    # Build the verification prompt
    pairs_text = ""
    for i, citation in enumerate(verified_citations):
        pairs_text += f"\n[Pair {i}]\n"
        pairs_text += f"CLAIM: {citation['claim']}\n"
        pairs_text += f"SOURCE: {citation['source_sentence']}\n"

    user_prompt = f"""Verify if each claim is faithfully supported by its source:
{pairs_text}

Check each pair and return JSON with results."""

    try:
        # Use Claude Sonnet for more accurate faithfulness verification
        result_text = claude_completion(
            messages=[
                {"role": "system", "content": FAITHFULNESS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=500,
            temperature=0
        )

        # Parse JSON response
        if result_text.startswith("```"):
            result_text = re.sub(r'^```(?:json)?\s*\n?', '', result_text)
            result_text = re.sub(r'\n?```\s*$', '', result_text)

        json_match = re.search(r'\{[\s\S]*\}', result_text)
        if json_match:
            result_text = json_match.group()

        parsed = json.loads(result_text)
        results = parsed.get("results", [])

    except Exception as e:
        # If verification fails, assume all are faithful (fail open)
        return {
            "faithful": verified_citations,
            "unfaithful": [],
            "warnings": [f"Faithfulness check failed: {str(e)}"]
        }

    # Separate faithful and unfaithful
    faithful = []
    unfaithful = []
    warnings = []

    for result in results:
        idx = result.get("claim_index", -1)
        if idx < 0 or idx >= len(verified_citations):
            continue

        citation = verified_citations[idx]

        if result.get("supported", True):
            faithful.append(citation)
        else:
            unfaithful.append({
                **citation,
                "unfaithful_reason": result.get("reason", "Claim not supported by source")
            })
            warnings.append(
                f"Unfaithful claim: \"{citation['claim'][:50]}...\" - {result.get('reason', 'Not supported')}"
            )

    # Handle any citations not in results (assume faithful)
    checked_indices = {r.get("claim_index") for r in results}
    for i, citation in enumerate(verified_citations):
        if i not in checked_indices:
            faithful.append(citation)

    return {
        "faithful": faithful,
        "unfaithful": unfaithful,
        "warnings": warnings
    }


# =============================================================================
# Part 4: Determine Final Status (PYTHON — no LLM)
# =============================================================================

def determine_status(parsed_response: dict, verification_result: dict, faithfulness_result: dict = None) -> tuple:
    """
    Determine final response status.

    Returns:
        (status, answer, refusal_reason)
    """
    if parsed_response.get("parse_error"):
        return ("insufficient_context", None, "Unable to generate a reliable response")

    if parsed_response.get("status") == "insufficient":
        reason = parsed_response.get("reason", "The documents don't contain enough information.")
        return ("insufficient_context", None, reason)

    verified = verification_result["verified_citations"]
    unverified = verification_result["unverified_citations"]
    total = len(verified) + len(unverified)

    answer = parsed_response.get("answer", "")

    if total == 0:
        return ("insufficient_context", None, "No verifiable sources found.")

    if len(unverified) > total / 2:
        return ("insufficient_context", None, "Unable to verify most claims.")

    # Check faithfulness if available
    if faithfulness_result:
        faithful = faithfulness_result.get("faithful", [])
        unfaithful = faithfulness_result.get("unfaithful", [])
        total_checked = len(faithful) + len(unfaithful)

        if total_checked > 0:
            # Majority unfaithful = refuse to answer
            if len(unfaithful) > total_checked / 2:
                return ("insufficient_context", None, "Unable to provide a reliable answer - claims could not be verified against sources.")

            # Some unfaithful = partial answer with warnings
            if len(unfaithful) > 0:
                return ("partial", answer, None)

    # All verified and faithful
    if len(unverified) == 0:
        return ("answered", answer, None)

    return ("partial", answer, None)


# =============================================================================
# Part 5: Enrich Citations with Metadata (PYTHON — no LLM)
# =============================================================================

def enrich_citations(verified_citations: list) -> list:
    """Add source metadata to verified citations."""
    enriched = []

    for citation in verified_citations:
        chunk = citation["chunk"]
        enriched.append({
            "claim": citation["claim"],
            "source_sentence": citation["source_sentence"],
            "source_title": chunk.get("title", ""),
            "source_url": chunk.get("url", ""),
            "chunk_id": chunk.get("chunk_id", "")
        })

    return enriched


# =============================================================================
# Part 6: Generate Suggested Followup (PYTHON — no LLM)
# =============================================================================

CATEGORY_TEMPLATES = {
    "credit-cards": "I can help with questions about credit scores, building credit, or how credit cards work.",
    "banking": "I can help with questions about savings accounts, checking accounts, or budgeting basics.",
    "mortgage": "I can help with questions about home buying, mortgage types, or the closing process.",
    "auto": "I can help with questions about car buying, auto loans, or electric vehicles."
}


def generate_suggested_followup(status: str, detected_categories: list) -> str:
    """Generate a helpful suggestion when needed."""
    if status not in ("insufficient_context", "partial"):
        return None

    if not detected_categories:
        return "I can help with questions about credit cards, banking, mortgages, and auto financing."

    suggestions = []
    for category in detected_categories:
        if category in CATEGORY_TEMPLATES:
            suggestions.append(CATEGORY_TEMPLATES[category])

    if suggestions:
        return " ".join(suggestions[:2])

    return "I can help with questions about credit cards, banking, mortgages, and auto financing."


# =============================================================================
# Main Generate Function
# =============================================================================

def generate_response(
    query: str,
    chunks: list,
    detected_categories: list = None,
    extracted_facts: list = None,
    known_gaps: list = None
) -> dict:
    """
    Generate a complete response with citations.

    Args:
        query: User's question
        chunks: Retrieved and reranked chunks
        detected_categories: Categories detected for the query
        extracted_facts: Optional pre-extracted facts from chunk reader (agentic path)
            [{"chunk_id": str, "fact": str, "quote": str}, ...]
        known_gaps: Optional list of identified information gaps (agentic path)

    Returns:
        Dict with answer, citations, status, etc.
    """
    # Part 1: Generate answer with citations (LLM call)
    llm_output, sentence_map = generate_answer_with_citations(
        query, chunks, extracted_facts, known_gaps
    )

    # Part 2: Parse LLM response
    parsed = parse_llm_response(llm_output)

    # If parse failed, retry once
    if parsed.get("parse_error"):
        llm_output, sentence_map = generate_answer_with_citations(query, chunks)
        parsed = parse_llm_response(llm_output)

    # Part 3a: Verify citations exist
    if parsed.get("parse_error") or parsed.get("status") == "insufficient":
        verification = {
            "verified_citations": [],
            "unverified_citations": [],
            "low_confidence_warnings": []
        }
        faithfulness = {"faithful": [], "unfaithful": [], "warnings": []}
    else:
        verification = verify_citations(parsed, sentence_map, chunks)

        # Part 3b: Verify faithfulness of claims (LLM call)
        if verification["verified_citations"]:
            faithfulness = verify_faithfulness(verification["verified_citations"])
        else:
            faithfulness = {"faithful": [], "unfaithful": [], "warnings": []}

    # Combine warnings
    all_warnings = verification["low_confidence_warnings"] + faithfulness.get("warnings", [])

    # Part 4: Determine final status (now includes faithfulness)
    status, answer, refusal_reason = determine_status(parsed, verification, faithfulness)

    # Clean answer - remove any sentence ID references
    if answer:
        answer = re.sub(r'\s*\[D\d+-S\d+\]\s*', ' ', answer)
        answer = re.sub(r'\s+', ' ', answer).strip()

    # Part 5: Enrich citations with metadata (only faithful ones)
    if status in ("answered", "partial"):
        # Use only faithful citations
        faithful_citations = faithfulness.get("faithful", verification["verified_citations"])
        citations = enrich_citations(faithful_citations)
        sources_used = list(set(c["source_url"] for c in citations if c["source_url"]))
    else:
        citations = []
        sources_used = []

    # Part 6: Generate suggested followup
    suggested_followup = generate_suggested_followup(status, detected_categories)

    return {
        "status": status,
        "answer": answer,
        "citations": citations,
        "low_confidence_warnings": all_warnings,
        "sources_used": sources_used,
        "refusal_reason": refusal_reason,
        "suggested_followup": suggested_followup,
        "used_enriched_context": extracted_facts is not None and len(extracted_facts) > 0
    }
