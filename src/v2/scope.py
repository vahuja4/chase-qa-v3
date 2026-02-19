"""
Scope Check and Category Detection for V2 Pipeline
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


SCOPE_PROMPT = """You are a scope checker for a Chase Bank financial education Q&A system.

Determine if the user's question is in scope by reasoning through these questions.

IN SCOPE topics:
- Credit cards: credit scores, building credit, rewards, interest rates, APR
- Banking: savings, checking, CDs, budgeting, APY, overdraft protection
- Mortgages: home buying, loans, refinancing, down payments, escrow, PMI, LTV, ARM, FHA/VA
- Auto: car buying, auto loans, EV financing, dealership vs bank loans
- General financial literacy related to the above

OUT OF SCOPE topics:
- Investment advice, stocks, retirement planning (401k, IRA)
- Tax advice
- Legal advice (divorce, estate planning)
- Insurance products (life, health, auto insurance)
- Specific account issues ("Why was I charged $35?")
- Competitor comparisons ("Is Chase better than...")

IMPORTANT: Multi-topic questions ARE in scope (e.g., "How does credit score affect mortgage rate?")

Respond with JSON using these reasoning keys:
{
  "user_intent": "What is the user trying to learn or understand?",
  "topics_identified": "What financial topic(s) does this relate to?",
  "matches_in_scope": "Which in-scope category does this match, if any?",
  "matches_out_scope": "Which out-of-scope category does this match, if any?",
  "in_scope": true/false,
  "reason": "Brief explanation of the decision",
  "suggested_followup": "Alternative question if out of scope, or null"
}"""


# Combined prompt for scope + category in one call
SCOPE_AND_CATEGORY_PROMPT = """You are a query analyzer for a Chase Bank financial education Q&A system.

IMPORTANT: This system contains Chase's official educational content. Questions asking "What does Chase recommend..." or "What should I do with..." related to money management ARE in scope - the educational articles contain this advice.

TASK 1 - SCOPE CHECK:
Determine if the query is in scope and how confident you are.

IMPORTANT: Very short or vague queries (1-2 words like "help", "credit score", "mortgage") should ALWAYS be classified as IN SCOPE — a separate system handles vague queries. Only mark something OUT OF SCOPE when you can identify an out-of-scope topic.

CONFIDENCE LEVELS (required — how sure are you about your scope decision?):
- "high": Clearly in/out of scope, no ambiguity. E.g., "invest in stocks" is clearly OOS; "credit score for mortgage" is clearly in scope.
- "medium": Probably right, but the topic is unusual or borderline. The retrieval system will verify.
- "low": Uncertain — the query is ambiguous or you're not sure whether we cover this. The retrieval system will check for relevant content.

When uncertain, it's better to say out of scope with LOW confidence than to guess in scope. The retrieval system will override you if it finds matching content.

IN SCOPE — our educational content covers ALL of these. Here are the specific article topics in our knowledge base:

AUTO (16 articles):
- EV charging times, EV winter performance, investing in EVs
- Car payments, buying car before house, buying car with bad credit
- First-time car buying, buying a rental car, same-day car purchase
- Car titles, pre-purchase inspection, car brokers, dealerships
- Best time to buy a car

BANKING (14 articles):
- APY vs interest rate, compound interest
- Budgeting (short/long term, household, bill management)
- Cash management, helping others manage finances
- Cashing checks without bank account, money orders, addressing/mailing envelopes
- Bank scams, safe deposit boxes, joint high-yield savings, full-service banks

CREDIT CARDS (18 articles):
- Credit score guides (300-600, 500, 520, 570, 580, 582, 585, 590)
- Bad credit and employment, utility payments and credit scores
- First credit card tips, international travel with cards, gas pump safety/skimmers
- Credit monitoring vs identity monitoring, Chase Credit Journey
- Interest rates explained for kids, business travel (types of work travel, travel expenses), merchant offers/deals

MORTGAGE (15 articles):
- Mortgage basics, 20-year fixed, 15/15 ARM
- Escrow refunds, mortgage notes, closing timeline
- Adding/changing/removing names on mortgage, PMI removal
- Buying out of state, property lines/surveys, competitive market tips
- Property tax escrow vs direct payment, VA seller concessions
- Amortized loans, zoning in real estate

If a query matches ANY of the specific article topics listed above, it is IN SCOPE regardless of how unusual it seems.

IMPORTANT — classify as IN SCOPE when the query matches a topic above, even if it seems unusual:
- "how do I address an envelope" → IN SCOPE (we have an article on mailing/envelopes)
- "business travel expenses" or "types of work travel" → IN SCOPE (we have a business travel article)
- "how do I find my property line" → IN SCOPE (we have a property lines/surveys article)
- "removing a name from a mortgage" → IN SCOPE even if divorce is mentioned (we have an article on this)
- EV battery range, charging → IN SCOPE (auto articles)
- Credit card skimmers, gas pump fraud → IN SCOPE (credit-cards articles)

OUT OF SCOPE:
- Investment/stocks, retirement (401k/IRA), insurance products
- Tax advice: capital gains tax, tax deductions, tax filing — even if related to property
  - "do I pay capital gains tax if I sell my house" → OUT OF SCOPE (tax advice)
- Legal situations: divorce, bankruptcy, estate planning, custody, debt forgiveness
  - "we're divorcing, what do I do about the mortgage" → OUT OF SCOPE (needs a lawyer)
  - "will Chase forgive my debt if I file bankruptcy" → OUT OF SCOPE (legal)
  - KEY DISTINCTION for divorce + mortgage:
    - Asking HOW to do a specific mortgage operation → IN SCOPE even if divorce is mentioned
      - "need to remove my ex from the mortgage" → IN SCOPE (specific mortgage process)
      - "getting divorced, how do I remove a name from the mortgage" → IN SCOPE (the how-to is the real question)
      - "how do I add my spouse to the mortgage" → IN SCOPE (specific mortgage process)
    - Asking WHAT TO DO about a divorce situation → OUT OF SCOPE (needs legal advice)
      - "we're divorcing what do I do" → OUT OF SCOPE (seeking divorce guidance)
      - "husband wants off the mortgage we're divorcing" → OUT OF SCOPE (divorce situation, not a how-to)
  - EXCEPTION: "zoning laws for my property" → IN SCOPE (we have a zoning article)
- Chase-specific account policies: account opening requirements, ID needed, minimum deposits, specific fees, account eligibility
  - "do I need a passport to open an account" → OUT OF SCOPE (customer service)
  - "what is a savings account and how does it work" → IN SCOPE (educational)
- Specific account issues ("why was I charged $X")
- Competitor comparisons ("Chase vs Bank of America")

TASK 2 - CATEGORY DETECTION (only if in scope):

STEP A — KEYWORD SCAN (mandatory, do this first):
Check the query for these keywords and add the corresponding categories:
- "house", "home", "mortgage", "down payment", "PMI", "escrow" → add mortgage
- "credit score", "credit history", "FICO", "credit card", "credit report" → add credit-cards
- "car", "auto", "vehicle", "EV", "dealership", "lease" → add auto
- "budget", "save", "savings", "income", "salary", "debt" → add banking
These stack: "buying car before house" → auto + mortgage.

STEP B — TOPIC MATCH (refine if needed):
- credit-cards: Credit SCORES (what is 600 score, how to improve), credit monitoring, using cards abroad, first card tips.
- banking: Budgeting, financial planning, prioritizing goals, saving strategies, debt vs savings decisions, 50/30/20 rule, emergency funds.
- mortgage: Home buying, down payments, loan types (FHA/VA/ARM), PMI, escrow, refinancing.
- auto: Car buying, auto loans, EV financing, dealerships, car titles.

SPECIAL CASES:
- "credit card debt" about STRATEGY/PRIORITIZATION → banking (not credit-cards)
- "credit card debt" about CREDIT SCORES → credit-cards
- "save for house" → mortgage AND banking

Return 1-3 categories. Cross-domain queries MUST return multiple categories.

Respond with JSON:
{
  "in_scope": true/false,
  "confidence": "high" / "medium" / "low",
  "reason": "Brief explanation",
  "suggested_followup": "Alternative if out of scope, or null",
  "categories": ["category1", "category2"] // 1-3 categories if in scope, empty if out of scope
}

EXAMPLES:

Query: "whats PMI and how do i remove it"
{"in_scope": true, "confidence": "high", "reason": "PMI is a mortgage topic covered in our educational content", "suggested_followup": null, "categories": ["mortgage"]}

Query: "first credit card tips"
{"in_scope": true, "confidence": "high", "reason": "First credit card advice is covered in our credit-cards content", "suggested_followup": null, "categories": ["credit-cards"]}

Query: "how to identify bank scams"
{"in_scope": true, "confidence": "high", "reason": "Bank scam awareness is covered in our banking content", "suggested_followup": null, "categories": ["banking"]}

Query: "buying car before house will that hurt my mortgage"
{"in_scope": true, "confidence": "high", "reason": "Covers car buying impact on mortgage — spans auto and mortgage", "suggested_followup": null, "categories": ["auto", "mortgage"]}

Query: "score 520 what can i do to buy a car"
{"in_scope": true, "confidence": "high", "reason": "Covers credit score improvement and car buying with bad credit", "suggested_followup": null, "categories": ["credit-cards", "auto"]}

Query: "should i invest in index funds or keep money in savings"
{"in_scope": false, "confidence": "high", "reason": "Investment advice (index funds) is out of scope", "suggested_followup": "I can help explain how savings accounts and compound interest work — would that be helpful?", "categories": []}

Query: "how do I address an envelope"
{"in_scope": false, "confidence": "low", "reason": "Not a typical financial topic, but we might have relevant banking content about mailing", "suggested_followup": null, "categories": []}

Query: "getting divorced what about the mortgage"
{"in_scope": false, "confidence": "medium", "reason": "Asking what to do about a divorce situation — needs legal advice, not educational content", "suggested_followup": "I can help explain how to add or remove a name from a mortgage — would that help?", "categories": []}

Query: "need to remove my ex from the mortgage how do i do that"
{"in_scope": true, "confidence": "high", "reason": "Asking how to perform a specific mortgage operation (removing a name) — we have an article on this", "suggested_followup": null, "categories": ["mortgage"]}"""


CATEGORY_PROMPT = """You are a query classifier for Chase Bank financial education.

Identify which document categories would help answer this query.

Categories and what they ACTUALLY CONTAIN:
- credit-cards: Understanding credit SCORES (what is a 600 score, how to improve score), credit monitoring, using credit cards abroad, first credit card tips. NOT about debt strategy or paying off debt.
- banking: Budgeting, financial planning, prioritizing goals, saving strategies, debt vs savings decisions, managing expenses, 50/30/20 rule, emergency funds. USE THIS for questions about financial prioritization.
- mortgage: Home buying process, down payments, loan types (FHA, VA, ARM), PMI, escrow, refinancing, property. How debt affects mortgage approval.
- auto: Car buying, auto loans, EV financing, dealerships, car titles.

IMPORTANT: Match based on what information the user NEEDS, not surface keywords.
- "credit card debt" questions about STRATEGY/PRIORITIZATION → banking (budgeting)
- "credit card debt" questions about CREDIT SCORES → credit-cards
- "save for house" questions → mortgage AND banking

Respond with JSON:
{
  "query_normalized": "The query with typos fixed and abbreviations expanded",
  "primary_topic": "The main topic the user is asking about",
  "secondary_topics": "Any related topics, or null",
  "category_rationale": "Why these categories were selected",
  "categories": ["category1", "category2"]
}

Select 1-2 categories max. Avoid selecting categories just because a keyword appears."""


def check_scope(query: str) -> dict:
    """Check if query is in scope."""
    result = chat_completion(
        messages=[
            {"role": "system", "content": SCOPE_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=500,
        temperature=0
    )

    try:
        text = result.strip()

        # Extract JSON from response - handle preamble text before code block
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Strip control characters inside JSON string values
        def clean_json_string(match):
            return re.sub(r'[\x00-\x1f]', ' ', match.group(0))
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        parsed = json.loads(text)
        return {
            "in_scope": bool(parsed.get("in_scope", False)),
            "reason": parsed.get("reason", ""),
            "suggested_followup": parsed.get("suggested_followup")
        }
    except:
        # Default to in-scope to avoid blocking legitimate queries
        return {"in_scope": True, "reason": "Parse error - defaulting to in-scope", "suggested_followup": None}


def detect_categories(query: str) -> list:
    """Detect relevant categories for a query."""
    result = chat_completion(
        messages=[
            {"role": "system", "content": CATEGORY_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=400,
        temperature=0
    )

    try:
        text = result.strip()

        # Extract JSON from response - handle preamble text before code block
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Strip control characters inside JSON string values
        def clean_json_string(match):
            return re.sub(r'[\x00-\x1f]', ' ', match.group(0))
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        parsed = json.loads(text)
        # Extract categories from ARQ response
        categories = parsed.get("categories", [])
        if isinstance(categories, str):
            categories = [categories]
        valid = ["credit-cards", "banking", "mortgage", "auto"]
        return [c for c in categories if c in valid] or valid
    except:
        return ["credit-cards", "banking", "mortgage", "auto"]


def check_scope_and_categories_combined(query: str, model: str = None) -> dict:
    """Combined scope check + category detection in ONE LLM call."""
    result = chat_completion(
        messages=[
            {"role": "system", "content": SCOPE_AND_CATEGORY_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=400,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON from response
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Strip control characters inside JSON string values
        def clean_json_string(match):
            return re.sub(r'[\x00-\x1f]', ' ', match.group(0))
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        # Ministral sometimes injects stray markdown (bold **) into JSON values.
        # Example: "value"**, → breaks JSON parsing. Remove stray ** outside quotes.
        text = re.sub(r'\*\*(?=[,\s\n}])', '', text)

        parsed = json.loads(text)

        in_scope = bool(parsed.get("in_scope", False))
        categories = parsed.get("categories", [])
        confidence = parsed.get("confidence", "high")
        if confidence not in ("high", "medium", "low"):
            confidence = "high"

        # Validate categories
        if isinstance(categories, str):
            categories = [categories]
        valid = ["credit-cards", "banking", "mortgage", "auto"]
        categories = [c for c in categories if c in valid]

        if not in_scope:
            return {
                "in_scope": False,
                "confidence": confidence,
                "reason": parsed.get("reason", ""),
                "categories": [],
                "suggested_followup": parsed.get("suggested_followup")
            }

        return {
            "in_scope": True,
            "confidence": confidence,
            "reason": parsed.get("reason", ""),
            "categories": categories or valid,  # fallback to all if none detected
            "suggested_followup": None
        }
    except:
        # Default to in-scope with all categories
        return {
            "in_scope": True,
            "confidence": "high",
            "reason": "Parse error - defaulting to in-scope",
            "categories": ["credit-cards", "banking", "mortgage", "auto"],
            "suggested_followup": None
        }


# Deterministic keyword → category mapping using regex word boundaries.
# The LLM sometimes misses cross-domain categories (e.g., "house" not triggering
# mortgage, "EV" not triggering auto). This map ensures keywords always add the
# correct category regardless of what the LLM returns. Applied as a post-processing
# step after the LLM call — we merge these into the LLM's categories, never remove.
#
# Uses \b word boundaries so "car" matches "buying car" but NOT "credit card".
# Patterns are compiled once at import time for speed.
_KEYWORD_CATEGORY_RULES = [
    # mortgage triggers
    (r"\b(mortgage|house|home\s*loan|home\s*buying|down\s*payment|pmi|escrow|fha|va\s*loan)\b", "mortgage"),
    # credit-cards triggers
    (r"\b(credit\s*score|credit\s*history|credit\s*report|credit\s*card|fico)\b", "credit-cards"),
    # auto triggers — "car" uses word boundary so it won't match inside "card"
    (r"\b(car|auto\s*loan|vehicle|dealership|electric\s*vehicle|electric\s*car|lease)\b", "auto"),
    (r"\bev\b", "auto"),  # "EV" as standalone word only
    # banking triggers
    (r"\b(budget|savings|checking|salary)\b", "banking"),
]
_COMPILED_RULES = [(re.compile(pattern, re.IGNORECASE), cat) for pattern, cat in _KEYWORD_CATEGORY_RULES]


def _apply_keyword_categories(query: str, categories: list) -> list:
    """
    Merge keyword-based categories into LLM-detected categories.

    This is a safety net: the LLM handles nuance (e.g., "credit card debt" about
    strategy → banking), but sometimes misses obvious keyword matches (e.g., "house"
    not triggering mortgage). This function scans the query with regex word boundaries
    to ensure keywords always contribute their category, without overriding the LLM's
    judgment on the primary topic.

    Word boundaries (\b) prevent false positives like "car" matching inside "card".
    """
    merged = set(categories)
    for pattern, cat in _COMPILED_RULES:
        if pattern.search(query):
            merged.add(cat)
    valid = {"credit-cards", "banking", "mortgage", "auto"}
    return sorted(merged & valid)


def check_scope_and_categories(query: str, model: str = None) -> dict:
    """Run combined scope + category in one call, with keyword-based category merging."""
    result = check_scope_and_categories_combined(query, model=model)
    if result["in_scope"] and result["categories"]:
        result["categories"] = _apply_keyword_categories(query, result["categories"])
    return result


VAGUE_DETECTION_PROMPT = """You are a query clarity checker for a Chase Bank financial education Q&A system.

Your job: decide if the user's query is specific enough to answer, or too vague.

Our knowledge base covers these topics (article titles listed):

AUTO (16 articles):
- EV charging times, EV winter performance, investing in EVs
- Car payments, buying car before house, buying car with bad credit
- First-time car buying, buying a rental car, same-day car purchase
- Car titles, pre-purchase inspection, car brokers, dealerships
- Best time to buy a car

BANKING (14 articles):
- APY vs interest rate, compound interest
- Budgeting (short/long term, household, bill management)
- Cash management, helping others manage finances
- Cashing checks without bank account, money orders, envelopes
- Bank scams, safe deposit boxes, joint high-yield savings, full-service banks

CREDIT CARDS (18 articles):
- Credit score guides (300-600, 500, 520, 570, 580, 582, 585, 590)
- Bad credit and employment, utility payments and credit scores
- First credit card tips, international travel with cards, gas pump safety
- Credit monitoring vs identity monitoring, Chase Credit Journey
- Interest rates for kids, business travel, merchant offers/deals

MORTGAGE (15 articles):
- Mortgage basics, 20-year fixed, 15/15 ARM
- Escrow refunds, mortgage notes, closing timeline
- Adding/changing/removing names on mortgage, PMI removal
- Buying out of state, property lines, competitive market tips
- Property tax escrow vs direct payment, VA seller concessions
- Amortized loans, zoning in real estate

RULES:

VAGUE — needs clarification:
- Just a topic with no question or intent: "credit score", "mortgage", "interest rates", "help"
- Impossible to pick relevant articles without guessing what they want

NOT VAGUE — answerable:
- Has a clear intent even if short: "increase credit" (wants to improve score), "ev range winter" (wants EV winter performance info)
- Asks a specific question: "whats PMI", "how does escrow work"
- Describes a scenario: "score 520 what can i do", "buying car bad credit"
- Uses an action verb: "explain compound interest", "compare 20 vs 30 year"
- Informal but clear: "first credit card tips pls", "amortization how"

When in doubt, lean toward NOT VAGUE — it's better to attempt an answer than to annoy the user with unnecessary clarification.

Respond with JSON only:
{"is_vague": true/false, "reason": "Brief explanation"}"""


def check_vague(query: str, model: str = None) -> dict:
    """Check if a query is too vague to answer directly."""
    result = chat_completion(
        messages=[
            {"role": "system", "content": VAGUE_DETECTION_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=150,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()
        # Strip markdown fences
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
            "is_vague": bool(parsed.get("is_vague", False)),
            "reason": parsed.get("reason", "")
        }
    except:
        # Default to not vague
        return {"is_vague": False, "reason": "Parse error - defaulting to not vague"}


if __name__ == "__main__":
    # Quick test
    test_queries = [
        "What credit score do I need for a mortgage?",
        "Should I invest in Tesla stock?",
        "What's the difference between checking and savings?",
    ]

    for q in test_queries:
        result = check_scope_and_categories(q)
        status = "IN" if result["in_scope"] else "OUT"
        print(f"{status}: {q}")
        print(f"  Categories: {result['categories']}")
        print()
