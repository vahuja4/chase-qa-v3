"""
LLM utilities for Chase Education Q&A

Uses configurable backend (Together API or HuggingFace) for scope checking,
category detection, reranking, and retrieval sufficiency checking.
"""

import json
import re
from llm_client import chat_completion


# =============================================================================
# System Prompts
# =============================================================================

SCOPE_CHECK_SYSTEM_PROMPT = """You are a scope checker for a Chase Bank financial education Q&A system.

Your job is to determine if a user's question falls within the allowed scope of topics.

ACKNOWLEDGMENTS — not actual questions:
If the input is just an acknowledgment, greeting, or conversational response (e.g., "ok", "thanks", "got it", "cool", "I see", "great", "hello"), mark it as out of scope with a friendly response suggesting they ask a question.

IN SCOPE — questions about:
- Credit cards: credit scores, building credit, credit card basics, rewards, interest rates, APR
- Personal banking: savings accounts, checking accounts, CDs, budgeting, bank basics, student banking, interest/APY, overdraft protection
- Mortgages: home buying, home loans, refinancing, down payments, closing costs, escrow, PMI, LTV, ARM, FHA/VA/conventional loans
- Auto: car buying, auto loans, EV/electric vehicles, car financing, dealership vs bank financing
- General financial literacy that relates to the above (comparing account types, understanding fees, how credit affects loans, etc.)

IMPORTANT - Multi-topic questions ARE in scope if the topics are in scope:
- "How does my credit score affect my mortgage rate?" → IN SCOPE (credit + mortgage)
- "I'm buying my first home - what should I know about down payments?" → IN SCOPE (mortgage)
- "What's the difference between checking and savings accounts?" → IN SCOPE (banking comparison)
- "Should I focus on building credit or saving money first?" → IN SCOPE (general financial literacy)
- "If I get an escrow refund, what should I do with it?" → IN SCOPE (mortgage/escrow)

OUT OF SCOPE — must refuse:
- Investment advice, stock recommendations, trading, retirement planning (401k, IRA, etc.)
- Tax advice or tax preparation
- Legal advice (divorce proceedings, estate planning, lawsuits)
- Insurance products (life, health, auto insurance policies - not related to loans)
- Specific account issues, transactions, or customer service requests ("Why was I charged $35?")
- Competitor comparisons ("Is Chase better than Bank of America?")
- Truly personalized advice requiring knowledge of someone's specific financial situation

Respond with ONLY a JSON object in this exact format:
{
    "in_scope": true/false,
    "reason": "brief explanation",
    "suggested_followup": "a related in-scope question" or null
}

Examples:

Query: "What is a good credit score?"
{"in_scope": true, "reason": "Question about credit scores", "suggested_followup": null}

Query: "How does my credit score affect my mortgage rate?"
{"in_scope": true, "reason": "Question about credit scores and mortgages - both in scope", "suggested_followup": null}

Query: "What's the difference between a checking and savings account?"
{"in_scope": true, "reason": "Comparison of banking products", "suggested_followup": null}

Query: "I'm buying my first home - what should I know about down payments?"
{"in_scope": true, "reason": "Question about mortgage down payments", "suggested_followup": null}

Query: "whats a good APY for savigns acount?"
{"in_scope": true, "reason": "Question about savings account interest rates (typos don't affect scope)", "suggested_followup": null}

Query: "Should I invest in index funds?"
{"in_scope": false, "reason": "Investment advice is outside my scope. I can help with credit cards, banking, mortgages, and auto financing.", "suggested_followup": "I can help with questions like 'How does my credit score affect loan rates?'"}

Query: "Why was I charged $35 yesterday?"
{"in_scope": false, "reason": "I can't help with specific account transactions. Please contact Chase customer service.", "suggested_followup": "I can explain how credit card fees generally work if that would help."}

Query: "Is Chase better than Bank of America?"
{"in_scope": false, "reason": "I can't make comparisons with competitor banks.", "suggested_followup": "I can explain what features to look for in a checking account."}

Query: "How do I handle my mortgage during a divorce?"
{"in_scope": false, "reason": "Questions involving legal matters like divorce require professional legal advice.", "suggested_followup": "I can explain general information about mortgage refinancing or removing a name from a mortgage."}

Query: "cool, got it"
{"in_scope": false, "reason": "I'm here to answer questions about credit cards, banking, mortgages, and auto financing. Feel free to ask!", "suggested_followup": null}"""

CATEGORY_SYSTEM_PROMPT = """You are a query classifier for a Chase Bank financial education Q&A system.

Given a user query, identify which content categories are relevant. Return ONLY the relevant categories as a JSON array.

Available categories:
- credit-cards: Credit scores, building credit, credit card basics, rewards, interest rates on cards
- banking: Savings accounts, checking accounts, budgeting, bank basics, student banking
- mortgage: Home buying, home loans, refinancing, down payments, closing costs, ARM, adjustable rate
- auto: Car buying, auto loans, EV/electric vehicles, car financing

Rules:
- Be SPECIFIC: prefer 1 category when the query clearly fits one topic
- Return 2-3 categories ONLY for genuine cross-domain queries (e.g., "credit score for mortgage" → credit-cards + mortgage)
- Handle typos and misspellings gracefully (e.g., "morgage" = mortgage, "intrest" = interest)
- When in doubt between 1 or 2 categories, choose the most specific single category

Examples:
- "adjustable rate mortgage" → ["mortgage"]
- "what is APR on credit cards" → ["credit-cards"]
- "how does credit score affect home loan" → ["credit-cards", "mortgage"]
- "savings account interest" → ["banking"]

Respond with ONLY a JSON array, no explanation."""

RERANK_SYSTEM_PROMPT = """You are a relevance scoring system. Given a user query and a list of document snippets, score each document's relevance to the query.

Score from 0-10 where:
- 0-2: Not relevant at all
- 3-4: Tangentially related but doesn't answer the query
- 5-6: Somewhat relevant, partially addresses the query
- 7-8: Relevant, addresses most of the query
- 9-10: Highly relevant, directly answers the query

Consider:
- Does the document directly address what the user is asking?
- Does it contain specific information (not just general advice)?
- Would this document help answer the user's question?

Respond with ONLY a JSON array of scores in the same order as the documents.
Example: [8, 3, 9, 5, 2]"""

# =============================================================================
# Function 1: Scope Checking
# =============================================================================

def check_scope(query: str) -> dict:
    """
    Check if a query falls within the allowed scope of topics.

    This runs FIRST, before any other processing.

    Args:
        query: User's question

    Returns:
        dict with keys:
            - in_scope: bool
            - reason: str
            - suggested_followup: str | None
    """
    result = chat_completion(
        messages=[
            {"role": "system", "content": SCOPE_CHECK_SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=200,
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
            "in_scope": bool(parsed.get("in_scope", False)),
            "reason": parsed.get("reason", ""),
            "suggested_followup": parsed.get("suggested_followup")
        }
    except:
        # If parsing fails, default to in-scope to avoid blocking legitimate queries
        return {
            "in_scope": True,
            "reason": "Unable to determine scope",
            "suggested_followup": None
        }


# =============================================================================
# Function 2: Category Detection
# =============================================================================

def detect_categories(query: str) -> list[str]:
    """
    Detect relevant content categories for a query using LLM.

    Only called if check_scope returns in_scope: true.

    Returns list of categories: credit-cards, banking, mortgage, auto
    """
    result = chat_completion(
        messages=[
            {"role": "system", "content": CATEGORY_SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=50,
        temperature=0
    )

    try:
        # Strip markdown code fences if present
        text = result.strip()
        if text.startswith("```"):
            text = re.sub(r'^```(?:json)?\s*\n?', '', text)
            text = re.sub(r'\n?```\s*$', '', text)

        categories = json.loads(text)
        valid = ["credit-cards", "banking", "mortgage", "auto"]
        return [c for c in categories if c in valid] or valid
    except:
        return ["credit-cards", "banking", "mortgage", "auto"]


# =============================================================================
# Function 3: Reranking
# =============================================================================

def rerank_with_llm(query: str, results: list, top_k: int) -> list:
    """
    Rerank search results using LLM relevance scoring.

    Args:
        query: User query
        results: List of search results with 'chunk' containing 'text' and 'title'
        top_k: Number of results to return

    Returns:
        Reranked results with 'rerank_score' added
    """
    if len(results) <= 1:
        return results

    # Limit to 8 documents to avoid LLM counting errors
    results_to_rank = results[:8] if len(results) > 8 else results
    num_docs = len(results_to_rank)

    docs_text = ""
    for i, r in enumerate(results_to_rank):
        text = r["chunk"]["text"][:400]
        title = r["chunk"]["title"]
        docs_text += f"\nDocument {i}: Title: {title}\nContent: {text}\n"

    user_prompt = f"""Query: {query}

{num_docs} Documents to score:
{docs_text}

Score each of the {num_docs} documents' relevance (0-10). Return ONLY a JSON array with exactly {num_docs} scores, one for each document in order."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=150,
        temperature=0
    )

    try:
        scores = json.loads(result)

        # Handle length mismatch by padding or truncating
        if len(scores) < len(results_to_rank):
            scores.extend([0] * (len(results_to_rank) - len(scores)))
        elif len(scores) > len(results_to_rank):
            scores = scores[:len(results_to_rank)]

        for r, score in zip(results_to_rank, scores):
            r["rerank_score"] = float(score)

        reranked = sorted(results_to_rank, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
    except:
        return results[:top_k]


# =============================================================================
# Tests
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("SCOPE CHECK TESTS")
    print("=" * 70)

    scope_tests = [
        "What is a 580 credit score?",
        "How do I open a savings account?",
        "Should I invest in Tesla stock?",
        "How do I file my taxes?",
        "Why did Chase charge me $50?",
        "Is Chase better than Bank of America?",
        "What's the best credit card for me?",
        "How do credit card rewards work?",
    ]

    for query in scope_tests:
        result = check_scope(query)
        status = "✓ IN" if result["in_scope"] else "✗ OUT"
        print(f"\n{status}: \"{query}\"")
        print(f"    Reason: {result['reason']}")
        if result["suggested_followup"]:
            print(f"    Followup: {result['suggested_followup']}")
