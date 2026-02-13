"""
Answer Generation for V2 Pipeline

Generates answers from extracted facts only - no access to raw documents.
"""

import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


GENERATION_PROMPT = """You are a helpful financial education assistant for Chase Bank.

Generate a clear, accurate answer using ONLY the provided facts.

CRITICAL RULES:
1. Use ONLY information from the provided facts - NO outside knowledge
2. Cite facts by index [0], [1], etc.
3. Distinguish between CLAIMS (directly stated in facts) and INFERENCES (logical implications)
4. When making an inference, explicitly acknowledge it in your answer using phrases like:
   - "While not explicitly stated, this suggests..."
   - "The sources don't specifically address X, but based on [fact], it's reasonable to..."
   - "Although not directly mentioned..."
5. Be CONCISE - 2-4 sentences max
6. Use a helpful, educational tone

Respond with JSON:
{
  "query_requires": "What does the user need to know to answer this question?",
  "facts_to_use": [0, 2, 5],
  "cannot_answer": "What aspects of the question lack supporting facts?",
  "answer": "Your answer with citations. Mark inferences explicitly.",
  "claims": [
    {"claim": "Statement directly supported by fact", "fact_index": 0}
  ],
  "inferences": [
    {"inference": "Logical implication not directly stated", "based_on": "What fact(s) support this reasoning", "fact_indices": [1, 3]}
  ],
  "gaps": "What information is missing" or null
}

IMPORTANT:
- "claims" = statements the facts directly make (verifiable)
- "inferences" = logical conclusions you drew from facts (acknowledged in answer)
- If the query asks something facts don't directly address, use inferences with acknowledgment rather than stating it as fact"""

MAX_FACTS = 15  # Limit facts to keep response manageable


def generate_answer(query: str, facts: list, model: str = None) -> dict:
    """
    Generate an answer from extracted facts.

    Args:
        query: User's question
        facts: List of facts with 'fact', 'quote', 'doc_id', 'title'
        model: Optional model key to use

    Returns:
        {
            "answer": str,
            "claims": [{"claim": str, "fact_index": int}, ...],
            "inferences": [{"inference": str, "based_on": str, "fact_indices": [int]}, ...],
            "gaps": str or None,
            "status": "answered" | "partial" | "insufficient_context"
        }
    """
    if not facts:
        return {
            "answer": None,
            "claims": [],
            "inferences": [],
            "gaps": "No relevant information found in the knowledge base.",
            "status": "insufficient_context"
        }

    # Limit facts to keep response manageable
    limited_facts = facts[:MAX_FACTS]

    # Format facts for the prompt (clean markdown from facts)
    facts_text = ""
    for i, f in enumerate(limited_facts):
        # Remove markdown bold/italic markers for cleaner generation
        fact_clean = f['fact'].replace('**', '').replace('*', '')
        facts_text += f"\n[{i}] {fact_clean}\n    Source: {f['title']}\n"

    user_content = f"""Question: {query}

Available Facts:
{facts_text}

Generate an answer using only these facts. Cite facts by index [0], [1], etc."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": GENERATION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=1000,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON from response - handle preamble text before code block
        # Try to find ```json ... ``` block first
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            # Find first { and last } for raw JSON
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

        # Normalize gaps to string or None
        if gaps_raw is None:
            gaps = None
        elif isinstance(gaps_raw, str):
            gaps = gaps_raw if gaps_raw else None
        elif isinstance(gaps_raw, list):
            # LLM sometimes returns list of gap objects
            gap_texts = []
            for g in gaps_raw:
                if isinstance(g, dict):
                    gap_texts.append(g.get("gap", str(g)))
                else:
                    gap_texts.append(str(g))
            gaps = "; ".join(gap_texts) if gap_texts else None
        else:
            gaps = str(gaps_raw) if gaps_raw else None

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
            "gaps": gaps,
            "status": status
        }
    except Exception as e:
        return {
            "answer": None,
            "claims": [],
            "inferences": [],
            "gaps": f"Error generating response: {str(e)}",
            "status": "insufficient_context"
        }


def format_answer_with_sources(answer: str, claims: list, facts: list, inferences: list = None) -> dict:
    """
    Format the final answer with source citations.

    Returns:
        {
            "answer": str (formatted with sources),
            "sources": [{"title": str, "doc_id": str}, ...]
        }
    """
    # Collect unique source indices from claims, inferences, AND answer text citations
    source_indices = set()

    for claim in claims:
        idx = claim.get("fact_index")
        if isinstance(idx, list):
            for i in idx:
                if i is not None and i < len(facts):
                    source_indices.add(i)
        elif idx is not None and idx < len(facts):
            source_indices.add(idx)

    if inferences:
        for inf in inferences:
            for idx in inf.get("fact_indices", []):
                if idx is not None and idx < len(facts):
                    source_indices.add(idx)

    # Also parse [N] citations directly from the answer text
    if answer:
        for match in re.findall(r'\[(\d+)\]', answer):
            idx = int(match)
            if idx < len(facts):
                source_indices.add(idx)

    sources = []
    seen_docs = set()
    for idx in sorted(source_indices):
        fact = facts[idx]
        doc_id = fact["doc_id"]
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            sources.append({
                "title": fact["title"],
                "doc_id": doc_id
            })

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":
    # Quick test
    test_facts = [
        {
            "fact": "Most conventional mortgages require a minimum credit score of 620",
            "quote": "Most conventional mortgage lenders require a minimum credit score of 620",
            "doc_id": "doc_001",
            "title": "Credit Scores and Home Loans"
        },
        {
            "fact": "FHA loans accept credit scores as low as 580 with 3.5% down payment",
            "quote": "FHA loans are available with scores as low as 580 if you can put 3.5% down",
            "doc_id": "doc_002",
            "title": "FHA Loan Guide"
        }
    ]

    query = "What credit score do I need for a mortgage?"
    result = generate_answer(query, test_facts)

    print(f"Status: {result['status']}")
    print(f"\nAnswer: {result['answer']}")
    print(f"\nClaims: {result['claims']}")
    if result['gaps']:
        print(f"\nGaps: {result['gaps']}")
