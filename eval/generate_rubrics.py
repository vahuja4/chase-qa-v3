#!/usr/bin/env python3
"""
Generate instance-specific binary rubrics for all in-scope golden answers.

Uses Claude Opus to analyze each golden answer and produce weighted pass/fail
criteria that can be scored by a cheaper model (Haiku) during eval.

Rubric design:
  - Essential (3 pts): Core facts that MUST appear. Missing = fundamentally incomplete.
  - Important (2 pts): Significant details that add real value. Missing = incomplete.
  - Optional  (1 pt):  Nice-to-have nuances, comparisons, examples. Missing = acceptable.

Each criterion is binary: the answer either contains the fact (pass) or doesn't (fail).
"""

import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OPUS_MODEL = "claude-opus-4-6"
FALLBACK_MODEL = "claude-sonnet-4-5-20250929"
MAX_TOKENS = 2000
TEMPERATURE = 0

EVAL_DIR = Path(__file__).parent
DEV_EVAL = EVAL_DIR / "dev_eval_set.json"
TEST_EVAL = EVAL_DIR / "test_eval_set.json"
HELD_OUT_EVAL = EVAL_DIR / "held_out_eval_set.json"
OUTPUT_FILE = EVAL_DIR / "rubrics.json"
HELD_OUT_OUTPUT = EVAL_DIR / "held_out_rubrics.json"

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an evaluation rubric designer for a RAG (Retrieval-Augmented Generation) pipeline that answers financial education questions using Chase Bank articles.

Your task: Given a user query and its verified golden answer, produce a structured rubric of binary (pass/fail) evaluation criteria.

## Rubric Design Rules

1. **Each criterion tests ONE specific factual claim or concept** from the golden answer.
   - Good: "States that EVs lose 39-41% range in cold weather"
   - Bad: "Provides accurate information about EV winter performance" (too vague)

2. **Criteria must be objectively judgable** — an evaluator should reach the same pass/fail verdict 95%+ of the time. Avoid criteria that require subjective quality judgments.

3. **Weight categories:**
   - **essential** (3 pts): The most critical facts that directly answer the query. An answer missing these is fundamentally wrong or useless. Typically 2-4 per rubric.
   - **important** (2 pts): Significant supporting details, specific numbers, or actionable advice. Missing these = incomplete but not wrong. Typically 2-4 per rubric.
   - **optional** (1 pt): Comparisons, edge cases, caveats, additional context. Missing these = still a good answer. Typically 1-3 per rubric.

4. **Total criteria per rubric: 5-9.** No fewer than 5, no more than 9.

5. **Criteria should be independent** — passing one should not automatically imply passing another.

6. **Do NOT create criteria for:**
   - Tone, style, or formatting
   - Information NOT in the golden answer
   - Generic qualities ("is accurate", "is helpful")

## Output Format

Return ONLY valid JSON (no markdown fences, no commentary):
{
  "criteria": [
    {
      "id": "C1",
      "description": "States that [specific fact from golden answer]",
      "type": "essential",
      "points": 3
    },
    ...
  ]
}"""

USER_TEMPLATE = """Query: {query}

Golden Answer: {golden_answer}

Source documents: {sources}

Generate the evaluation rubric for this query."""

# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------
def call_opus(system: str, user: str, model: str = OPUS_MODEL) -> str:
    """Call Claude API with the given prompts."""
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=system,
        messages=[{"role": "user", "content": user}]
    )
    return response.content[0].text.strip()


def parse_rubric_json(text: str) -> dict:
    """Parse JSON from model response, handling markdown fences."""
    import re
    # Strip markdown fences if present
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*\n?', '', text)
        text = re.sub(r'\n?```\s*$', '', text)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_in_scope_queries(held_out: bool = False) -> list:
    """Load all in-scope queries (those with golden_answer) from eval sets."""
    queries = []

    if held_out:
        eval_sets = [(HELD_OUT_EVAL, "held_out")]
    else:
        eval_sets = [(DEV_EVAL, "dev"), (TEST_EVAL, "test")]

    for eval_path, prefix in eval_sets:
        if not eval_path.exists():
            print(f"  Warning: {eval_path} not found, skipping")
            continue
        with open(eval_path) as f:
            data = json.load(f)
        for item in data:
            if item.get("golden_answer"):
                queries.append({
                    "id": f"{prefix}_Q{item['id']}",
                    "query": item["query"],
                    "golden_answer": item["golden_answer"],
                    "sources": ", ".join(
                        f"{s['doc_id']} ({s['title']})" for s in item.get("sources", [])
                    ),
                    "category": item.get("category", []),
                    "difficulty": item.get("difficulty", ""),
                })

    return queries


def generate_rubrics(model: str = OPUS_MODEL, held_out: bool = False) -> dict:
    """Generate rubrics for all in-scope queries."""
    queries = load_in_scope_queries(held_out=held_out)
    print(f"Generating rubrics for {len(queries)} in-scope queries using {model}...")

    rubrics = {}
    for i, q in enumerate(queries):
        qid = q["id"]
        print(f"  [{i+1}/{len(queries)}] {qid}: {q['query'][:60]}...")

        user_msg = USER_TEMPLATE.format(
            query=q["query"],
            golden_answer=q["golden_answer"],
            sources=q["sources"],
        )

        try:
            raw = call_opus(SYSTEM_PROMPT, user_msg, model=model)
            rubric = parse_rubric_json(raw)

            # Validate structure
            assert "criteria" in rubric, "Missing 'criteria' key"
            assert 5 <= len(rubric["criteria"]) <= 9, \
                f"Expected 5-9 criteria, got {len(rubric['criteria'])}"

            # Compute max_score
            max_score = sum(c["points"] for c in rubric["criteria"])

            rubrics[qid] = {
                "query": q["query"],
                "category": q["category"],
                "difficulty": q["difficulty"],
                "criteria": rubric["criteria"],
                "max_score": max_score,
                "num_criteria": len(rubric["criteria"]),
            }

            # Brief summary
            types = {}
            for c in rubric["criteria"]:
                types[c["type"]] = types.get(c["type"], 0) + 1
            type_str = ", ".join(f"{k}={v}" for k, v in sorted(types.items()))
            print(f"           → {len(rubric['criteria'])} criteria ({type_str}), max={max_score}")

        except Exception as e:
            print(f"           ✗ ERROR: {e}")
            # Store error for debugging
            rubrics[qid] = {
                "query": q["query"],
                "error": str(e),
            }

        # Small delay to avoid rate limits
        if i < len(queries) - 1:
            time.sleep(0.5)

    return rubrics


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate evaluation rubrics")
    parser.add_argument("--held-out", action="store_true",
                        help="Generate rubrics for held-out eval set")
    args = parser.parse_args()

    # Try Opus first, fall back to Sonnet
    model = OPUS_MODEL
    try:
        # Quick test call
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        client.messages.create(
            model=model,
            max_tokens=10,
            messages=[{"role": "user", "content": "test"}]
        )
        print(f"Using model: {model}")
    except Exception as e:
        print(f"Opus not available ({e}), falling back to {FALLBACK_MODEL}")
        model = FALLBACK_MODEL

    rubrics = generate_rubrics(model=model, held_out=args.held_out)

    # Summary stats
    success = sum(1 for r in rubrics.values() if "criteria" in r)
    errors = sum(1 for r in rubrics.values() if "error" in r)
    total_criteria = sum(r.get("num_criteria", 0) for r in rubrics.values())

    print(f"\n{'='*60}")
    print(f"Generated {success} rubrics ({errors} errors)")
    print(f"Total criteria: {total_criteria}")
    print(f"Avg criteria per query: {total_criteria/max(success,1):.1f}")

    # Save
    output = HELD_OUT_OUTPUT if args.held_out else OUTPUT_FILE
    with open(output, "w") as f:
        json.dump(rubrics, f, indent=2)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
