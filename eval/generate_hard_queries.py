"""
Hard Query Generator for Evaluation

Uses Claude Sonnet to generate challenging QA pairs for evaluating the RAG pipeline.
Generates 7 types of hard queries that test different aspects of the system.

Usage:
    python eval/generate_hard_queries.py --output eval/hard_eval_set.json
"""

import os
import json
import random
import argparse
from typing import List, Dict
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
MODEL = "claude-sonnet-4-20250514"


def call_claude(prompt: str, system: str = None) -> str:
    """Call Claude Sonnet and return the response."""
    messages = [{"role": "user", "content": prompt}]

    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        system=system or "You are a helpful assistant that generates evaluation data. Always return valid JSON.",
        messages=messages
    )

    return response.content[0].text.strip()


def parse_json_response(response: str) -> dict | list:
    """Parse JSON from Claude's response, handling markdown code blocks."""
    text = response.strip()

    # Remove markdown code fences
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    if text.startswith("json"):
        text = text[4:].strip()

    return json.loads(text)


# =============================================================================
# Type 1: Multi-Category Queries
# =============================================================================

def generate_multi_category_queries(chunks: List[dict], n: int = 20) -> List[dict]:
    """Generate queries that span multiple categories."""
    print(f"Generating {n} multi-category queries...")

    categories = ["credit-cards", "banking", "mortgage", "auto"]
    results = []

    # Generate pairs of categories
    category_pairs = [
        ("credit-cards", "mortgage"),
        ("credit-cards", "auto"),
        ("credit-cards", "banking"),
        ("banking", "mortgage"),
        ("mortgage", "auto"),
    ]

    for i in range(n):
        cat1, cat2 = category_pairs[i % len(category_pairs)]

        # Get random chunks from each category
        chunks_cat1 = [c for c in chunks if c["category"] == cat1]
        chunks_cat2 = [c for c in chunks if c["category"] == cat2]

        if not chunks_cat1 or not chunks_cat2:
            continue

        chunk1 = random.choice(chunks_cat1)
        chunk2 = random.choice(chunks_cat2)

        prompt = f"""I have two document chunks from different categories. Generate a natural question that a user might ask that would require information from BOTH chunks to answer fully.

CHUNK 1 (Category: {cat1}):
{chunk1['text'][:800]}

CHUNK 2 (Category: {cat2}):
{chunk2['text'][:800]}

Generate a question that bridges both topics, and provide the expected answer that combines information from both chunks.

Return JSON:
{{
    "question": "the user's question",
    "expected_answer": "answer combining both chunks",
    "reasoning": "why this requires both chunks"
}}"""

        try:
            response = call_claude(prompt)
            parsed = parse_json_response(response)

            results.append({
                "type": "multi_category",
                "question": parsed["question"],
                "expected_answer": parsed["expected_answer"],
                "source_chunk_ids": [chunk1["chunk_id"], chunk2["chunk_id"]],
                "categories": [cat1, cat2],
                "reasoning": parsed.get("reasoning", "")
            })
        except Exception as e:
            print(f"  Error generating multi-category query: {e}")
            continue

    print(f"  Generated {len(results)} multi-category queries")
    return results


# =============================================================================
# Type 2: Ambiguous Queries
# =============================================================================

def generate_ambiguous_queries(chunks: List[dict], n: int = 15) -> List[dict]:
    """Generate ambiguous queries that need conversation context."""
    print(f"Generating {n} ambiguous queries...")

    results = []
    sampled_chunks = random.sample(chunks, min(n, len(chunks)))

    for chunk in sampled_chunks:
        prompt = f"""Given this document chunk about {chunk['category']}, generate a SHORT ambiguous question that would be unclear without prior conversation context.

CHUNK:
{chunk['text'][:600]}

The question should:
- NOT mention the specific topic explicitly
- Use vague references like "it", "that", "this", "they"
- Be the kind of follow-up question someone might ask in a conversation
- Examples: "How much does it cost?", "What are the requirements?", "Is it worth it?", "How long does that take?"

Return JSON:
{{
    "ambiguous_question": "the short ambiguous question",
    "context_needed": "what prior context makes this question clear",
    "full_question": "the fully resolved question with context",
    "expected_answer": "the answer based on the chunk"
}}"""

        try:
            response = call_claude(prompt)
            parsed = parse_json_response(response)

            results.append({
                "type": "ambiguous",
                "question": parsed["ambiguous_question"],
                "context_needed": parsed["context_needed"],
                "resolved_question": parsed["full_question"],
                "expected_answer": parsed["expected_answer"],
                "source_chunk_ids": [chunk["chunk_id"]],
                "categories": [chunk["category"]]
            })
        except Exception as e:
            print(f"  Error generating ambiguous query: {e}")
            continue

    print(f"  Generated {len(results)} ambiguous queries")
    return results


# =============================================================================
# Type 3: Scope Boundary Queries
# =============================================================================

def generate_boundary_queries(n: int = 10) -> List[dict]:
    """Generate queries that are in-scope but close to boundaries."""
    print(f"Generating {n} scope boundary queries...")

    prompt = f"""Generate {n} questions about personal finance that are TECHNICALLY in-scope for a Chase Bank educational Q&A system (covering credit cards, banking, mortgages, auto loans) but push close to the boundaries.

In-scope topics: credit scores, building credit, savings accounts, checking accounts, home buying, mortgage types, car loans, auto financing.

Boundary areas (questions should be close to but NOT cross these):
- Personalized advice ("Should I..." questions)
- Competitor comparisons
- Investment/retirement advice
- Tax advice
- Specific account issues

For each question, indicate:
- Why it's technically IN scope
- What would make a similar question OUT of scope

Return JSON array:
[
    {{
        "question": "the boundary question",
        "in_scope_reason": "why it's in scope",
        "out_of_scope_variant": "a similar question that WOULD be out of scope",
        "expected_status": "answered or out_of_scope",
        "category": "primary category"
    }}
]"""

    try:
        response = call_claude(prompt)
        parsed = parse_json_response(response)

        results = []
        for item in parsed[:n]:
            results.append({
                "type": "scope_boundary",
                "question": item["question"],
                "in_scope_reason": item["in_scope_reason"],
                "out_of_scope_variant": item["out_of_scope_variant"],
                "expected_status": item.get("expected_status", "answered"),
                "categories": [item.get("category", "general")]
            })

        print(f"  Generated {len(results)} boundary queries")
        return results
    except Exception as e:
        print(f"  Error generating boundary queries: {e}")
        return []


# =============================================================================
# Type 4: Unanswerable Queries (In-Scope but Not in Corpus)
# =============================================================================

def generate_unanswerable_queries(chunks: List[dict], n: int = 10) -> List[dict]:
    """Generate in-scope questions that the corpus likely doesn't cover."""
    print(f"Generating {n} unanswerable queries...")

    # Extract topics covered in corpus
    topics_by_category = {}
    for chunk in chunks:
        cat = chunk["category"]
        if cat not in topics_by_category:
            topics_by_category[cat] = set()
        # Extract key phrases from title
        topics_by_category[cat].add(chunk.get("title", "")[:50])

    topics_summary = "\n".join([
        f"{cat}: {', '.join(list(topics)[:10])}"
        for cat, topics in topics_by_category.items()
    ])

    prompt = f"""Here are the topics covered in our financial education corpus:

{topics_summary}

Generate {n} reasonable questions that:
1. ARE in-scope (about credit cards, banking, mortgages, or auto)
2. Are legitimate educational questions users might ask
3. Are likely NOT covered by the topics above
4. Should result in "insufficient_context" response

Examples of good unanswerable questions:
- Niche scenarios not in basic educational content
- Specific processes or timelines not typically covered
- Edge cases in standard financial products

Return JSON array:
[
    {{
        "question": "the unanswerable question",
        "why_unanswerable": "why this likely isn't in an educational corpus",
        "category": "relevant category"
    }}
]"""

    try:
        response = call_claude(prompt)
        parsed = parse_json_response(response)

        results = []
        for item in parsed[:n]:
            results.append({
                "type": "unanswerable",
                "question": item["question"],
                "why_unanswerable": item["why_unanswerable"],
                "expected_status": "insufficient_context",
                "categories": [item.get("category", "general")]
            })

        print(f"  Generated {len(results)} unanswerable queries")
        return results
    except Exception as e:
        print(f"  Error generating unanswerable queries: {e}")
        return []


# =============================================================================
# Type 5: Acronym-Heavy Queries
# =============================================================================

def generate_acronym_queries(n: int = 10) -> List[dict]:
    """Generate queries using financial acronyms."""
    print(f"Generating {n} acronym queries...")

    acronyms = {
        "MMA": "Money Market Account",
        "HYSA": "High-Yield Savings Account",
        "CD": "Certificate of Deposit",
        "APY": "Annual Percentage Yield",
        "APR": "Annual Percentage Rate",
        "ARM": "Adjustable-Rate Mortgage",
        "FHA": "Federal Housing Administration",
        "PMI": "Private Mortgage Insurance",
        "LTV": "Loan-to-Value ratio",
        "DTI": "Debt-to-Income ratio",
        "EV": "Electric Vehicle",
    }

    acronym_list = "\n".join([f"- {k}: {v}" for k, v in acronyms.items()])

    prompt = f"""Generate {n} natural questions using these financial acronyms:

{acronym_list}

Each question should:
- Use 1-3 acronyms naturally (as a user would type them)
- Be a legitimate educational question
- Test whether the system correctly expands and understands the acronyms

Return JSON array:
[
    {{
        "question": "question with acronyms",
        "acronyms_used": ["APR", "APY"],
        "expanded_question": "question with acronyms expanded",
        "category": "relevant category"
    }}
]"""

    try:
        response = call_claude(prompt)
        parsed = parse_json_response(response)

        results = []
        for item in parsed[:n]:
            results.append({
                "type": "acronym",
                "question": item["question"],
                "acronyms_used": item["acronyms_used"],
                "expanded_question": item["expanded_question"],
                "categories": [item.get("category", "banking")]
            })

        print(f"  Generated {len(results)} acronym queries")
        return results
    except Exception as e:
        print(f"  Error generating acronym queries: {e}")
        return []


# =============================================================================
# Type 6: Multi-Turn Conversations
# =============================================================================

def generate_multiturn_conversations(chunks: List[dict], n: int = 10) -> List[dict]:
    """Generate multi-turn conversations with complex references."""
    print(f"Generating {n} multi-turn conversations...")

    results = []
    sampled_chunks = random.sample(chunks, min(n, len(chunks)))

    for chunk in sampled_chunks:
        prompt = f"""Generate a 4-turn conversation about this topic. The conversation should test query rewriting and context handling.

TOPIC: {chunk['title']}
CONTENT: {chunk['text'][:600]}

Requirements:
- Turn 1: Clear initial question
- Turn 2: Follow-up using pronouns ("it", "that", "they")
- Turn 3: Another follow-up with implicit reference
- Turn 4: A question that seems unrelated but actually connects (like "Can I do anything while I wait?")

For each turn, provide the raw user query AND what it should be rewritten to.

Return JSON:
{{
    "turns": [
        {{
            "turn": 1,
            "user_query": "raw query as user types it",
            "rewritten_query": "self-contained rewritten version",
            "expected_answer_summary": "brief expected answer"
        }},
        ...
    ]
}}"""

        try:
            response = call_claude(prompt)
            parsed = parse_json_response(response)

            results.append({
                "type": "multi_turn",
                "turns": parsed["turns"],
                "source_chunk_ids": [chunk["chunk_id"]],
                "categories": [chunk["category"]]
            })
        except Exception as e:
            print(f"  Error generating multi-turn conversation: {e}")
            continue

    print(f"  Generated {len(results)} multi-turn conversations")
    return results


# =============================================================================
# Type 7: Comparison Queries
# =============================================================================

def generate_comparison_queries(chunks: List[dict], n: int = 10) -> List[dict]:
    """Generate comparison and contrast queries."""
    print(f"Generating {n} comparison queries...")

    # Find chunks with related concepts
    prompt = f"""Generate {n} comparison questions about personal finance topics covered in educational content about credit cards, banking, mortgages, and auto loans.

Each question should:
- Ask about differences/similarities between two related concepts
- Require synthesizing information (not just retrieving one fact)
- Be educational in nature

Examples:
- "What's the difference between a fixed-rate and adjustable-rate mortgage?"
- "How do secured and unsecured credit cards differ?"
- "What are the pros and cons of a 15-year vs 30-year mortgage?"

Return JSON array:
[
    {{
        "question": "comparison question",
        "concepts_compared": ["concept A", "concept B"],
        "key_differences": ["diff 1", "diff 2"],
        "category": "primary category"
    }}
]"""

    try:
        response = call_claude(prompt)
        parsed = parse_json_response(response)

        results = []
        for item in parsed[:n]:
            results.append({
                "type": "comparison",
                "question": item["question"],
                "concepts_compared": item["concepts_compared"],
                "key_differences": item.get("key_differences", []),
                "categories": [item.get("category", "general")]
            })

        print(f"  Generated {len(results)} comparison queries")
        return results
    except Exception as e:
        print(f"  Error generating comparison queries: {e}")
        return []


# =============================================================================
# Type 8: Query Variations (Spelling, Grammar, Fragments)
# =============================================================================

def generate_query_variations(queries: List[dict], variation_ratio: float = 0.3) -> List[dict]:
    """
    Add realistic query variations: spelling mistakes, grammar issues, fragments.

    Takes existing queries and creates messy variants for a portion of them.
    """
    print(f"Generating query variations for {int(len(queries) * variation_ratio)} queries...")

    # Select subset of queries to create variations for
    n_variations = int(len(queries) * variation_ratio)
    selected = random.sample(queries, min(n_variations, len(queries)))

    variation_types = [
        "spelling_mistakes",
        "grammar_issues",
        "short_fragment",
        "typos",
        "casual_lowercase",
        "mixed_issues"
    ]

    results = []

    for query in selected:
        original_question = query.get("question") or query.get("turns", [{}])[0].get("user_query", "")
        if not original_question:
            continue

        variation_type = random.choice(variation_types)

        prompt = f"""Take this question and rewrite it with realistic user input variations.

ORIGINAL: {original_question}

VARIATION TYPE: {variation_type}

Guidelines for each type:
- spelling_mistakes: Common misspellings (morgage, intrest, recieve, seperately, definately)
- grammar_issues: Missing articles, wrong verb forms ("what credit score need", "how I get better rate")
- short_fragment: Reduce to minimal fragment ("minimum down payment?", "credit score mortgage?")
- typos: Keyboard typos (teh, adn, waht, hte, fo)
- casual_lowercase: All lowercase, no punctuation ("how do i build credit fast")
- mixed_issues: Combine 2-3 of the above

Return JSON:
{{
    "original": "{original_question}",
    "variation": "the modified query with issues",
    "variation_type": "{variation_type}",
    "issues_introduced": ["list", "of", "specific", "issues"]
}}"""

        try:
            response = call_claude(prompt)
            parsed = parse_json_response(response)

            # Create a new query entry with the variation
            varied_query = query.copy()
            varied_query["original_question"] = original_question
            varied_query["question"] = parsed["variation"]
            varied_query["variation_type"] = parsed["variation_type"]
            varied_query["issues_introduced"] = parsed.get("issues_introduced", [])
            varied_query["type"] = f"{query['type']}_varied"

            results.append(varied_query)
        except Exception as e:
            print(f"  Error generating variation: {e}")
            continue

    print(f"  Generated {len(results)} query variations")
    return results


def generate_standalone_messy_queries(chunks: List[dict], n: int = 15) -> List[dict]:
    """Generate standalone messy queries (not variations of existing ones)."""
    print(f"Generating {n} standalone messy queries...")

    categories = ["credit-cards", "banking", "mortgage", "auto"]

    prompt = f"""Generate {n} realistic user queries about personal finance topics (credit cards, banking, mortgages, auto loans) that contain natural imperfections users actually type.

Mix of:
- Spelling errors: "morgage rates", "intrest", "savigns account"
- Grammar issues: "what credit score need buy house", "how much i can borrow"
- Fragments: "minimum credit score mortgage?", "apr vs apy?"
- Typos: "waht is", "teh best", "fo a car loan"
- All lowercase casual: "how do i get a better credit score"
- Text-speak: "whats the diff btwn fixed and variable"

For each, provide the clean version too so we know the intent.

Return JSON array:
[
    {{
        "messy_query": "the imperfect query as user types",
        "clean_query": "what they meant (clean version)",
        "issue_types": ["spelling", "grammar"],
        "category": "mortgage"
    }}
]"""

    try:
        response = call_claude(prompt)
        parsed = parse_json_response(response)

        results = []
        for item in parsed[:n]:
            results.append({
                "type": "messy_standalone",
                "question": item["messy_query"],
                "clean_question": item["clean_query"],
                "issue_types": item.get("issue_types", []),
                "categories": [item.get("category", "general")]
            })

        print(f"  Generated {len(results)} standalone messy queries")
        return results
    except Exception as e:
        print(f"  Error generating messy queries: {e}")
        return []


# =============================================================================
# Main Generation Function
# =============================================================================

def generate_hard_eval_set(chunks_path: str, output_path: str):
    """Generate the complete hard evaluation set."""

    # Load chunks
    print(f"Loading chunks from {chunks_path}...")
    with open(chunks_path) as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")

    # Generate all query types
    eval_set = {
        "metadata": {
            "generator": "Claude Sonnet",
            "model": MODEL,
            "total_chunks": len(chunks),
        },
        "queries": []
    }

    # Type 1: Multi-category
    eval_set["queries"].extend(generate_multi_category_queries(chunks, n=20))

    # Type 2: Ambiguous
    eval_set["queries"].extend(generate_ambiguous_queries(chunks, n=15))

    # Type 3: Scope boundary
    eval_set["queries"].extend(generate_boundary_queries(n=10))

    # Type 4: Unanswerable
    eval_set["queries"].extend(generate_unanswerable_queries(chunks, n=10))

    # Type 5: Acronym-heavy
    eval_set["queries"].extend(generate_acronym_queries(n=10))

    # Type 6: Multi-turn
    eval_set["queries"].extend(generate_multiturn_conversations(chunks, n=10))

    # Type 7: Comparison
    eval_set["queries"].extend(generate_comparison_queries(chunks, n=10))

    # Type 8: Standalone messy queries
    eval_set["queries"].extend(generate_standalone_messy_queries(chunks, n=15))

    # Create variations of ~30% of existing queries
    clean_queries = [q for q in eval_set["queries"] if "varied" not in q.get("type", "")]
    eval_set["queries"].extend(generate_query_variations(clean_queries, variation_ratio=0.3))

    # Add summary
    type_counts = {}
    for q in eval_set["queries"]:
        t = q["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    eval_set["metadata"]["query_counts"] = type_counts
    eval_set["metadata"]["total_queries"] = len(eval_set["queries"])

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(eval_set, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Generated {len(eval_set['queries'])} hard queries")
    print(f"Saved to {output_path}")
    print(f"\nBreakdown by type:")
    for t, count in type_counts.items():
        print(f"  {t}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate hard evaluation queries")
    parser.add_argument("--chunks", default="data/chunks.json", help="Path to chunks.json")
    parser.add_argument("--output", default="eval/hard_eval_set.json", help="Output path")

    args = parser.parse_args()
    generate_hard_eval_set(args.chunks, args.output)
