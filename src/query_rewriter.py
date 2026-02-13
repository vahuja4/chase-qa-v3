"""
Query Rewriter for Chase Education Q&A

Rewrites follow-up queries to be self-contained before scope checking and retrieval.
"""

import json
import re

from llm_client import chat_completion

# Acronym dictionary for expansion
ACRONYMS = {
    # Savings & Banking
    "MMA": "Money Market Account",
    "HYSA": "High-Yield Savings Account",
    "CD": "Certificate of Deposit",
    "APY": "Annual Percentage Yield",
    "ACH": "Automated Clearing House",
    "ATM": "Automated Teller Machine",

    # Credit
    "APR": "Annual Percentage Rate",
    "FICO": "FICO credit score",
    "DTI": "Debt-to-Income ratio",
    "FCRA": "Fair Credit Reporting Act",
    "FTC": "Federal Trade Commission",

    # Mortgage
    "ARM": "Adjustable-Rate Mortgage",
    "FHA": "Federal Housing Administration",
    "VA": "Veterans Affairs loan",
    "USDA": "USDA loan",
    "PMI": "Private Mortgage Insurance",
    "LTV": "Loan-to-Value ratio",
    "HOA": "Homeowners Association",
    "SOFR": "Secured Overnight Financing Rate",

    # Auto
    "EV": "Electric Vehicle",
    "DMV": "Department of Motor Vehicles",

    # Other
    "SSN": "Social Security Number",
    "TIN": "Tax Identification Number",
}


def expand_acronyms(text: str) -> str:
    """Expand known acronyms in text."""
    words = text.split()
    expanded = []
    for word in words:
        # Strip punctuation for matching
        clean = word.rstrip('?.,!').upper()
        if clean in ACRONYMS:
            # Preserve original punctuation
            punct = word[len(clean):] if len(word) > len(clean) else ''
            expanded.append(f"{ACRONYMS[clean]}{punct}")
        else:
            expanded.append(word)
    return ' '.join(expanded)

REWRITE_SYSTEM_PROMPT = """You are a query rewriter for a Q&A system. Your job is to rewrite follow-up questions to be self-contained.

Rules:
1. If the query is already self-contained (has a clear subject and topic), return it unchanged
2. If the query has pronouns (it, that, they, them, this, these, there) or references, resolve them using the conversation context
3. If the query is a follow-up question, include the relevant topic from the conversation
4. Keep the rewritten query concise — a single search query, not a paragraph
5. Preserve the user's intent exactly — don't add assumptions or change the meaning
6. Only look at the last 2-3 turns of conversation for context

Respond with ONLY a JSON object:
{"rewritten_query": "the rewritten query", "was_rewritten": true/false}

Examples:

History: User asked "What's a good credit score?" Assistant explained 670+
Query: "How do I get there?"
{"rewritten_query": "How do I achieve a good credit score of 670 or higher?", "was_rewritten": true}

History: User asked about safe deposit boxes
Query: "How much do they cost?"
{"rewritten_query": "How much do safe deposit boxes cost?", "was_rewritten": true}

History: User asked about mortgages
Query: "What is a good credit score?"
{"rewritten_query": "What is a good credit score?", "was_rewritten": false}

History: User asked about 15-year vs 30-year mortgages
Query: "Which is better?"
{"rewritten_query": "Which is better, a 15-year or 30-year mortgage?", "was_rewritten": true}

History: User asked about mortgage down payments, Assistant said 20% is typical
Query: "What if I can't afford that?"
{"rewritten_query": "What if I can't afford a 20% down payment on a mortgage?", "was_rewritten": true}

History: User asked about credit scores
Query: "What about my taxes?"
{"rewritten_query": "How do credit scores affect my taxes?", "was_rewritten": true}

History: User asked about opening a checking account
Query: "Requirements?"
{"rewritten_query": "What are the requirements for opening a checking account?", "was_rewritten": true}

History: User asked for personalized recommendation, Assistant declined but suggested "I can explain how different types of credit card rewards work"
Query: "lets go with your suggestion"
{"rewritten_query": "How do different types of credit card rewards work?", "was_rewritten": true}"""


# Patterns that suggest a query needs rewriting
PRONOUN_PATTERNS = [
    r'\b(it|that|this|these|those|there|they|them|its|their|your|you)\b',
]

REFERENCE_PATTERNS = [
    r'\b(suggestion|recommendation|option|advice|mentioned|said|above)\b',
]

CONTINUATION_PATTERNS = [
    r'\b(more|also|too|another|other|instead|rather|else)\b',
]


def needs_rewriting(query: str) -> bool:
    """
    Heuristic to check if a query likely needs rewriting.

    Returns True if query contains pronouns, is very short, or has continuation words.
    Returns False if query appears self-contained.

    This is an optimization — when in doubt, return True and let the LLM decide.
    """
    query_lower = query.lower()

    # Check for pronouns
    for pattern in PRONOUN_PATTERNS:
        if re.search(pattern, query_lower):
            return True

    # Check for reference words (e.g., "your suggestion", "that recommendation")
    for pattern in REFERENCE_PATTERNS:
        if re.search(pattern, query_lower):
            return True

    # Check for continuation words
    for pattern in CONTINUATION_PATTERNS:
        if re.search(pattern, query_lower):
            return True

    # Very short queries (3 words or fewer) often need context
    word_count = len(query.split())
    if word_count <= 3:
        return True

    # Query appears self-contained
    return False


def rewrite_query(conversation_history: list, current_query: str) -> dict:
    """
    Rewrite a follow-up query to be self-contained using LLM.

    Args:
        conversation_history: List of {"role": "user"|"assistant", "content": str}
        current_query: The current user query to potentially rewrite

    Returns:
        {"rewritten_query": str, "was_rewritten": bool}
    """
    # Build conversation context (last 2-3 turns only)
    recent_history = conversation_history[-4:] if len(conversation_history) > 4 else conversation_history

    context_text = ""
    for turn in recent_history:
        role = "User" if turn["role"] == "user" else "Assistant"
        content = turn["content"][:500]  # Truncate long responses
        context_text += f"{role}: {content}\n"

    user_prompt = f"""Conversation history:
{context_text}

Current query to rewrite: "{current_query}"

Rewrite the query to be self-contained if needed."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=150,
        temperature=0
    )

    try:
        # Strip markdown code fences if present (Ministral wraps JSON in ```)
        text = result.strip()
        if text.startswith("```"):
            text = re.sub(r'^```(?:json)?\s*\n?', '', text)
            text = re.sub(r'\n?```\s*$', '', text)

        parsed = json.loads(text)
        return {
            "rewritten_query": parsed.get("rewritten_query", current_query),
            "was_rewritten": bool(parsed.get("was_rewritten", False))
        }
    except:
        # If parsing fails, return original query
        return {
            "rewritten_query": current_query,
            "was_rewritten": False
        }


def rewrite_query_if_needed(conversation_history: list, current_query: str) -> dict:
    """
    Main entry point for query rewriting.

    Always uses LLM when conversation history exists - the LLM decides
    whether rewriting is needed (returns was_rewritten: false if not).

    Args:
        conversation_history: List of previous turns (can be None or empty)
        current_query: The current user query

    Returns:
        {"rewritten_query": str, "was_rewritten": bool}
    """
    # Step 1: Expand acronyms first
    expanded_query = expand_acronyms(current_query)
    acronyms_expanded = expanded_query != current_query

    # No history = just return with acronym expansion
    if not conversation_history or len(conversation_history) == 0:
        return {
            "rewritten_query": expanded_query,
            "was_rewritten": acronyms_expanded
        }

    # Use LLM to rewrite (let the LLM decide if rewriting is needed)
    result = rewrite_query(conversation_history, expanded_query)

    # Mark as rewritten if either acronyms were expanded or LLM rewrote
    if acronyms_expanded and not result["was_rewritten"]:
        result["was_rewritten"] = True

    return result


# =============================================================================
# Tests
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("QUERY REWRITER TESTS")
    print("=" * 70)

    # Test needs_rewriting heuristic
    print("\n### needs_rewriting() heuristic ###\n")

    heuristic_tests = [
        ("What is a credit score?", False),
        ("How much do they cost?", True),
        ("What about that?", True),
        ("Requirements?", True),
        ("More info", True),
        ("What is the minimum down payment for a mortgage?", False),
    ]

    for query, expected in heuristic_tests:
        result = needs_rewriting(query)
        status = "✓" if result == expected else "✗"
        print(f"{status} \"{query}\" -> needs_rewriting={result}")
