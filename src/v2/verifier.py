"""
Per-Claim Verification for V2 Pipeline

Verifies each claim is supported by its cited fact.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


VERIFICATION_PROMPT = """You are a fact-checker verifying if a claim is supported by a source.

Given:
- A claim from an answer
- A fact that supposedly supports it
- The original quote from the source document

Determine if the claim is SUPPORTED by the fact/quote.

SUPPORTED means:
- The claim is accurate based on what the fact/quote says
- The claim may be a subset or summary of the fact (this is OK)
- The claim uses different wording but conveys the same meaning (this is OK)

NOT SUPPORTED means:
- The claim adds information NOT present in the fact/quote
- The claim contradicts or misrepresents the fact/quote
- The claim exaggerates or overstates what the fact says

IMPORTANT: A claim does NOT need to include every detail from the fact. Partial but accurate claims ARE supported.

Respond with JSON:
{
  "claim_asserts": "What does the claim state?",
  "fact_states": "What does the fact/quote say?",
  "is_accurate": "Is the claim accurate based on the fact? (yes/no)",
  "adds_false_info": "Does the claim add info not in the fact? (yes/no)",
  "supported": true/false,
  "reason": "Brief explanation"
}"""


def verify_claim(claim: str, fact: dict, model: str = None) -> dict:
    """
    Verify a single claim against its cited fact.

    Args:
        claim: The claim from the generated answer
        fact: The fact with 'fact', 'quote', 'title'
        model: Optional model key to use

    Returns:
        {"supported": bool, "reason": str}
    """
    user_content = f"""Claim: {claim}

Fact: {fact['fact']}

Original Quote: "{fact['quote']}"

Source: {fact['title']}

Is this claim supported by the fact and quote?"""

    result = chat_completion(
        messages=[
            {"role": "system", "content": VERIFICATION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=300,
        temperature=0,
        model=model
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

        # Clean newlines inside JSON string values
        def clean_json_string(match):
            s = match.group(0)
            return s.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        parsed = json.loads(text)
        return {
            "supported": bool(parsed.get("supported", False)),
            "reason": parsed.get("reason", "")
        }
    except:
        # Default to NOT supported on parse error (conservative)
        return {"supported": False, "reason": "Parse error - could not verify claim"}


def verify_all_claims(claims: list, facts: list, model: str = None) -> dict:
    """
    Verify all claims in parallel.

    Args:
        claims: List of {"claim": str, "fact_index": int}
        facts: List of facts that were used for generation
        model: Optional model key to use

    Returns:
        {
            "results": [{"claim": str, "supported": bool, "reason": str}, ...],
            "all_supported": bool,
            "supported_count": int,
            "total_claims": int
        }
    """
    if not claims:
        return {
            "results": [],
            "all_supported": True,
            "supported_count": 0,
            "total_claims": 0
        }

    # Prepare verification tasks
    tasks = []
    for claim_info in claims:
        claim_text = claim_info.get("claim", "")
        fact_idx = claim_info.get("fact_index", 0)

        # Handle case where LLM returns list of indices instead of single int
        if isinstance(fact_idx, list):
            fact_idx = fact_idx[0] if fact_idx else 0

        # Ensure fact_idx is an int
        try:
            fact_idx = int(fact_idx)
        except (TypeError, ValueError):
            fact_idx = 0

        if fact_idx < len(facts):
            tasks.append((claim_text, facts[fact_idx]))
        else:
            # Invalid fact index - mark as not supported
            tasks.append((claim_text, None))

    # Run verifications in parallel
    results = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = []
        for claim_text, fact in tasks:
            if fact:
                futures.append(executor.submit(verify_claim, claim_text, fact, model))
            else:
                # No fact to verify against
                futures.append(None)

        for i, future in enumerate(futures):
            claim_text = tasks[i][0]
            if future:
                verification = future.result()
                results.append({
                    "claim": claim_text,
                    "supported": verification["supported"],
                    "reason": verification["reason"]
                })
            else:
                results.append({
                    "claim": claim_text,
                    "supported": False,
                    "reason": "No fact available for verification"
                })

    supported_count = sum(1 for r in results if r["supported"])

    return {
        "results": results,
        "all_supported": supported_count == len(results),
        "supported_count": supported_count,
        "total_claims": len(results)
    }


def determine_final_status(generation_status: str, verification: dict) -> str:
    """
    Determine final status based on generation and verification.

    Returns: "answered" | "partial" | "insufficient_context"
    """
    if generation_status == "insufficient_context":
        return "insufficient_context"

    if verification["total_claims"] == 0:
        return generation_status

    if verification["all_supported"]:
        return generation_status  # Keep "answered" or "partial"
    elif verification["supported_count"] > 0:
        return "partial"
    else:
        return "insufficient_context"


if __name__ == "__main__":
    # Quick test
    test_claims = [
        {"claim": "Conventional mortgages require at least 620 credit score", "fact_index": 0},
        {"claim": "FHA loans allow scores as low as 580", "fact_index": 1}
    ]

    test_facts = [
        {
            "fact": "Most conventional mortgages require a minimum credit score of 620",
            "quote": "Most conventional mortgage lenders require a minimum credit score of 620",
            "title": "Credit Scores and Home Loans"
        },
        {
            "fact": "FHA loans accept credit scores as low as 580 with 3.5% down payment",
            "quote": "FHA loans are available with scores as low as 580 if you can put 3.5% down",
            "title": "FHA Loan Guide"
        }
    ]

    result = verify_all_claims(test_claims, test_facts)
    print(f"All supported: {result['all_supported']}")
    print(f"Supported: {result['supported_count']}/{result['total_claims']}")
    for r in result["results"]:
        status = "✓" if r["supported"] else "✗"
        print(f"  {status} {r['claim']}")
        print(f"    Reason: {r['reason']}")
