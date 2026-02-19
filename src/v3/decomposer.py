"""
Query Decomposer for V3 Pipeline

Breaks multi-hop queries into focused sub-queries so each can retrieve
independently. The cross-encoder then reranks the merged candidate pool
against the original query to filter noise.

Single-concept queries pass through unchanged.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


DECOMPOSE_PROMPT = """You are a query analyzer for a financial education Q&A system.

Given a user question, do TWO things:
1. Determine if it asks about MULTIPLE distinct financial concepts that would be found in
   DIFFERENT documents. If so, break it into 2-3 focused sub-queries.
2. Classify the query into exactly one of these types so we can tailor the answer format:
   - "comparison": pros/cons, trade-offs, "vs", "worth it", "which is better", advantages/disadvantages
   - "process": how-to steps, laws, rights, protections, agencies, dispute procedures
   - "numerical": dollar amounts, percentages, thresholds, rates, "how much", cost questions
   - "synthesis": multi-topic query spanning different documents (use when needs_decomposition is true)
   - "eligibility": requirements, qualifications, "can I get", "do I qualify", "what do I need", approval criteria
   - "definition": "what is", "explain", "how does X work", general concepts (default)

RULES:
1. Only decompose if the query clearly spans DIFFERENT financial products or domains
   (e.g., credit score AND mortgage, car loan AND house buying, savings AND debt payoff)
2. Each sub-query should target ONE specific concept that would match ONE document
3. Keep sub-queries natural and self-contained — each should work as a standalone search query
4. If the query is about a single topic, return it unchanged
5. Maximum 3 sub-queries
6. Do NOT add topics the user didn't ask about
7. For query_type: if needs_decomposition is true, prefer "synthesis" unless the query is
   clearly a comparison or numerical question
8. Use "eligibility" when the user asks about requirements, qualifications, or whether they can get/qualify for something

CRITICAL — Do NOT decompose these patterns (they are single-document questions):
- "what is X and how does it work" → ONE article covers both definition and mechanics
- "what is X and how does it affect Y" → when X and Y are the same domain (e.g., escrow waiver + mortgage)
- "X: what is it, do I need one" → definition + advice from same article
- "how does X work and how long does it take" → process details from same article
- "what is X and should I get one" → definition + recommendation from same article
- "who pays for X" or "X costs who pays what" → single cost-breakdown article
- Asking TWO questions about the SAME financial product is NOT multi-hop

Only decompose when the sub-topics would clearly live in SEPARATE articles:
- Different financial products (car loan + mortgage, credit card + savings account)
- Different life domains (debt payoff + home buying readiness)
- Specific score/situation + separate product eligibility (580 score context + mortgage requirements)
- Two named products being compared (Freedom Unlimited vs Freedom Rise)

Examples:

Query: "i got a car loan now want to buy house will that hurt me"
→ Multi-topic: car loan impact + mortgage requirements (different products)
{"needs_decomposition": true, "sub_queries": ["how does a car loan affect mortgage eligibility", "what credit score and DTI do I need for a mortgage"], "query_type": "synthesis"}

Query: "should i save emergency fund or pay credit cards first"
→ Multi-topic: savings strategy + debt payoff (different domains)
{"needs_decomposition": true, "sub_queries": ["how much should I save in an emergency fund", "how to budget for savings and debt payoff"], "query_type": "synthesis"}

Query: "can i get a mortgage with a 580 credit score"
→ Multi-topic: 580 score context + mortgage eligibility (different documents)
{"needs_decomposition": true, "sub_queries": ["what does a 580 credit score mean for loan approval", "what credit score and requirements do I need for a mortgage"], "query_type": "synthesis"}

Query: "whats the diff between freedom unlimited and freedom rise"
→ Multi-topic: two distinct card products (separate articles for each)
{"needs_decomposition": true, "sub_queries": ["what are the key features of Chase Freedom Unlimited", "what are the key features of Chase Freedom Rise"], "query_type": "comparison"}

Query: "my partner has bad credit how does that affect our joint mortgage"
→ Multi-topic: joint mortgage mechanics + credit score usage on joint applications (different articles)
{"needs_decomposition": true, "sub_queries": ["how do joint mortgages work", "whose credit score is used on a joint mortgage application"], "query_type": "synthesis"}

Query: "what is PMI and how do i get rid of it"
→ Single topic: PMI (definition + removal are in the SAME document)
{"needs_decomposition": false, "sub_queries": ["what is PMI and how do i get rid of it"], "query_type": "definition"}

Query: "what does a mortgage underwriter do and how long does it take"
→ Single topic: underwriting process (role + timeline covered in same article)
{"needs_decomposition": false, "sub_queries": ["what does a mortgage underwriter do and how long does it take"], "query_type": "definition"}

Query: "escrow waiver what is it and do i need one"
→ Single topic: escrow waiver (definition + advice in same article)
{"needs_decomposition": false, "sub_queries": ["escrow waiver what is it and do i need one"], "query_type": "definition"}

Query: "property lien what is it and will it mess up my home purchase"
→ Single topic: property liens (definition + impact covered in same article)
{"needs_decomposition": false, "sub_queries": ["property lien what is it and will it mess up my home purchase"], "query_type": "definition"}

Query: "closing costs who pays what between buyer and seller"
→ Single topic: closing cost breakdown (who-pays-what is one article)
{"needs_decomposition": false, "sub_queries": ["closing costs who pays what between buyer and seller"], "query_type": "numerical"}

Query: "buying house in flood zone what do i need to know"
→ Single topic: flood zone home buying (risks + requirements in same article)
{"needs_decomposition": false, "sub_queries": ["buying house in flood zone what do i need to know"], "query_type": "definition"}

Query: "gift money for down payment is that allowed and what are the rules"
→ Single topic: gift money rules (allowance + rules in same article)
{"needs_decomposition": false, "sub_queries": ["gift money for down payment is that allowed and what are the rules"], "query_type": "eligibility"}

Query: "im a daca recipient can i buy a house"
→ Single topic: DACA home buying eligibility (one article covers this)
{"needs_decomposition": false, "sub_queries": ["can a DACA recipient buy a house"], "query_type": "eligibility"}

Query: "590 credit score trying to buy a car whats my situation look like"
→ Single topic: buying a car with bad credit (590 is context, not a separate question)
{"needs_decomposition": false, "sub_queries": ["buying a car with a 590 credit score"], "query_type": "eligibility"}

Query: "whats the best time to buy a car"
→ Single topic: car buying timing
{"needs_decomposition": false, "sub_queries": ["whats the best time to buy a car"], "query_type": "definition"}

Query: "how much does PMI cost"
→ Single topic: PMI cost
{"needs_decomposition": false, "sub_queries": ["how much does PMI cost"], "query_type": "numerical"}

Respond with JSON only."""


def decompose_query(query: str, model: str = None) -> dict:
    """
    Decompose a multi-hop query into focused sub-queries.

    Args:
        query: User's question
        model: Optional model key

    Returns:
        {
            "needs_decomposition": bool,
            "sub_queries": [str, ...],   # 1-3 sub-queries
            "query_type": str,           # comparison|process|numerical|synthesis|definition
            "original_query": str
        }
    """
    result = chat_completion(
        messages=[
            {"role": "system", "content": DECOMPOSE_PROMPT},
            {"role": "user", "content": query}
        ],
        max_tokens=300,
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

        # Strip control characters
        text = re.sub(r'"[^"]*"', lambda m: re.sub(r'[\x00-\x1f]', ' ', m.group(0)), text)

        parsed = json.loads(text)
        needs_decomp = parsed.get("needs_decomposition", False)
        sub_queries = parsed.get("sub_queries", [query])

        # Validate sub-queries
        if not sub_queries or not isinstance(sub_queries, list):
            sub_queries = [query]
        # Cap at 3
        sub_queries = sub_queries[:3]

        # Validate query_type
        valid_types = {"comparison", "process", "numerical", "synthesis", "definition", "eligibility"}
        query_type = parsed.get("query_type", "definition")
        if query_type not in valid_types:
            query_type = "definition"

        return {
            "needs_decomposition": needs_decomp,
            "sub_queries": sub_queries,
            "query_type": query_type,
            "original_query": query
        }
    except Exception:
        # Fallback: no decomposition
        return {
            "needs_decomposition": False,
            "sub_queries": [query],
            "query_type": "definition",
            "original_query": query
        }
