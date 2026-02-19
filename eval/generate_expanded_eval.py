"""
Generate expanded eval set for 307-doc corpus.

Two-pass approach:
  Pass 1: Generate queries with metadata (6 sets, sub-batched ~10 docs each)
  Pass 2: Ground golden answers to source docs

Usage:
  python eval/generate_expanded_eval.py --test                # Phase A: 10-query test sample
  python eval/generate_expanded_eval.py --pass1               # Generate all 6 Pass 1 sets (in-scope only)
  python eval/generate_expanded_eval.py --pass1 --set 1       # Generate just set 1
  python eval/generate_expanded_eval.py --pass1-oos           # Generate OOS + vague for all 6 sets
  python eval/generate_expanded_eval.py --pass1-oos --set 1   # Generate OOS + vague for set 1
  python eval/generate_expanded_eval.py --pass2               # Ground all golden answers
  python eval/generate_expanded_eval.py --pass2 --set 1       # Ground just set 1
  python eval/generate_expanded_eval.py --discover-pairs      # Discover multi-hop document pairs
  python eval/generate_expanded_eval.py --multihop            # Generate + ground multi-hop queries
  python eval/generate_expanded_eval.py --multihop --pass1    # Generate multi-hop queries only
  python eval/generate_expanded_eval.py --multihop --pass2    # Ground multi-hop golden answers only
  python eval/generate_expanded_eval.py --adversarial           # Generate adversarial queries (rewrites + hard negatives + pass2)
  python eval/generate_expanded_eval.py --adversarial --pass1   # Generate adversarial queries only (no golden answers)
  python eval/generate_expanded_eval.py --adversarial --pass2   # Ground adversarial golden answers only
  python eval/generate_expanded_eval.py --merge               # Merge all sets + multihop + adversarial into one file
"""

import argparse
import json
import sys
import time
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from llm_client import chat_completion

# Claude Sonnet for high-quality eval generation
GENERATOR_MODEL = "claude-sonnet"

OUTPUT_DIR = Path(__file__).parent / "expanded"

# ---------- Templates ----------

PASS1_INSCOPE_TEMPLATE = """You are designing evaluation queries for a Chase Bank financial education Q&A system. The system uses RAG over 307 educational articles in 4 categories: **auto**, **banking**, **credit-cards**, **mortgage**.

The system must:
- Answer in-scope financial education questions using only the corpus
- Reject out-of-scope queries (investment advice, tax advice, legal advice, customer service, competitor comparisons)
- Ask for clarification on vague queries

Below are the documents available for this batch. For in-scope queries, you must ONLY use documents from this list as primary sources.

#### AVAILABLE DOCUMENTS

```
{doc_list}
```

---

### QUERY COUNT

Generate exactly **{count}** in-scope queries. Each must be answerable from ONE document in the list above (single-doc only).

---

### IN-SCOPE QUERY DESIGN

Each in-scope query must feel like it was typed by a real person in a chat box — not a formal question from a textbook.

#### Voice and style

- **Misspellings**: Include 1-2 natural typos in ~40% of queries. Use realistic errors — swapped letters (teh → the), dropped letters (gettng, closng, morgage), phonetic spelling (reciept, garentee), doubled letters (expensses). Never make every query misspelled.
- **Text-speak**: Occasionally use abbreviations (pls, yr, whats, dont, wont, im, diff, acct, dti, hysa, ev). Don't overdo it — max 2 per query.
- **Fragments**: Many queries should NOT be complete sentences. Real users type "car broker what do they actually do" not "What is the role of a car broker?"
- **No question mark**: ~30% of queries should omit the question mark.
- **Emotional register**: Vary across queries —
  - Frustrated: "ugh negative equity on my trade in what now"
  - Anxious: "can i really lease a car online??"
  - Confused: "money factor what even is that"
  - Skeptical: "green auto loan sounds too good to be true"
  - Bored/casual: "whats msrp anyway"
  - Neutral/factual: "average cost EV ownership"
- **ALL CAPS emphasis**: Occasionally use for emphasis: "what NOT to put", "do i NEED this"
- **Lowercase throughout**: Almost all queries should be entirely lowercase.

#### Query length variety (IMPORTANT — do NOT make every query a long sentence)

- **Short (2-5 words)** — AT LEAST 25% of queries. Fragments, quick lookups, single-concept questions. Real users often type just a few words into search/chat:
  - "sticker price meaning"
  - "underwater on my car"
  - "how fast to charge"
  - "that lease multiplier thing"
  - "coverage if car totaled"
  - "changing ownership paperwork"
- **Ultra-short and ambiguous (2-3 words)** — AT LEAST 2 per batch. These are the hardest retrieval challenges. The user gives almost NO context — just a concept or problem. These test whether the system can retrieve the right doc from minimal signal:
  - "bad credit score" (no mention of car, loan, or mortgage — system must infer)
  - "cash needed upfront" (could be auto, mortgage, or general)
  - "current rates" (what kind? auto? mortgage? savings?)
  - "fees at signing" (buying? refinancing? leasing?)
  - "rent or own" (car? house? equipment?)
  - "too much debt" (what about it? how to calculate? how to improve?)
  - "redo my loan" (mortgage? auto? student loans?)
  - "spending cap" (credit card limit? budget? loan max?)
- **Medium (6-12 words)** — ~40% of queries. Typical questions with some context.
- **Long (13+ words)** — ~30% of queries. Situational, multi-part, emotional.

If all your queries are 10+ words, you are doing it wrong. Include short punchy fragments.

#### Query type variety

Use a diverse mix of these types (not exhaustive — invent new types that fit):

- `numerical_extraction` — specific numbers/percentages/dollar amounts
- `comparison` — A vs B
- `definition_plus_process` — what is X AND how do I do Y
- `multi_factor_analysis` — weighing multiple factors, not yes/no
- `situational_advice` — user describes their situation, asks what to do
- `misconception_correction` — user assumes something wrong
- `inverse_extraction` — what NOT to do, risks, downsides
- `process_extraction` — step-by-step how-to
- `simplified_explanation` — "explain like im 10"
- `practical_safety` — security/fraud/protection advice
- `numerical_comparison` — comparing dollar amounts or percentages
- `decision_support` — help deciding between options
- `validation` — "is this legit?"
- `obscure_concept` — niche product/concept
- `balanced_analysis` — pros AND cons
- `timeline_plus_risk_factors` — how long + what can go wrong
- `feature_explanation` — how a product feature works
- `concept_explanation` — explain a financial concept
- `eligibility_check` — "can I do X with my situation?"
- `cost_breakdown` — "how much does X cost and what's included?"

#### Difficulty levels

- **easy** (~25%): Straightforward extraction from one clear section
- **medium** (~40%): Requires reading across multiple sections, or mild inference
- **hard** (~35%): Cross-doc synthesis, nuanced judgment, multi-part reasoning, non-obvious answer

#### Coverage

- Spread queries across the available documents — do NOT cluster on a few docs.
- Each query should test a DISTINCT aspect of the content. No two queries should test the same thing.

#### VOCABULARY DIVERSITY (CRITICAL)

Real users do NOT know article titles or topic names. They describe their SITUATION, their PROBLEM, their GOAL — using everyday words.

**RULE: Write queries the way a real person would type them — from their lived experience, NOT from the document's vocabulary. Use the text preview to understand what the doc covers, then imagine a person in that situation typing a question.**

Transformation techniques:
- Technical terms → everyday language: "delinquency" → "missed my payments"
- Product jargon → situational phrasing: "escrow waiver" → "skipping the escrow account"
- Process names → user goals: "preapproval" → "getting approved before i start looking"
- Feature names → user experiences: "negative equity" → "owe more than the car is worth"
- Category labels → plain descriptions: "cash to close" → "how much cash at the closing table"
- Abbreviations → descriptions: "P2P payment" → "sending money to friends from my phone"
- Concept names → metaphors: "full-service bank" → "everything under one roof"

---

### OUTPUT FORMAT

```json
{{
  "id": 1,
  "query": "the user's query text",
  "query_type": "descriptive_type_label",
  "difficulty": "easy|medium|hard",
  "category": ["{category}"],
  "golden_answer": "DO NOT WRITE YET — will be written in Pass 2",
  "sources": [
    {{"doc_id": "doc_XXX"}}
  ],
  "notes": "What this query tests."
}}
```

---

### QUALITY CHECKLIST (verify before submitting)

- [ ] Exactly {count} in-scope queries
- [ ] ALL sources are from the available doc list above
- [ ] No two queries test the same thing
- [ ] Query text reads like a real person typed it in a chat box
- [ ] ~40% have misspellings or text-speak
- [ ] ~30% omit the question mark
- [ ] Emotional register varies
- [ ] Available docs are spread across queries — not clustered
- [ ] Difficulty spread: ~25% easy, ~40% medium, ~35% hard
- [ ] `golden_answer` says "DO NOT WRITE YET" for all queries
- [ ] VOCABULARY: Queries use everyday words, NOT technical terms or jargon from the document text
- [ ] LENGTH: At least 25% of queries are short (2-5 words), including at least 2 ultra-short (2-3 words). NOT every query is a long sentence.

---

Now generate all {count} queries. Return ONLY the JSON array."""


OOS_VAGUE_TEMPLATE = """You are designing out-of-scope and vague evaluation queries for a Chase Bank financial education Q&A system. The system uses RAG over 307 educational articles in 4 categories: **auto**, **banking**, **credit-cards**, **mortgage**.

Below are the **{category}** documents in our corpus. Use these as context for creating bait keywords and ambiguous topics — your OOS queries must reference real topics from these docs.

#### AVAILABLE {category_upper} DOCUMENTS

```
{doc_list}
```

---

### QUERY MIX

Generate exactly **{total}** queries with this distribution:

| Type | Count | Description |
|------|-------|-------------|
| Out-of-scope (tricky) | {oos} | Contains in-scope bait keywords but actual intent is OOS |
| Vague | {vague} | Too ambiguous to answer — should trigger clarification |

---

### OUT-OF-SCOPE QUERY DESIGN

Every OOS query must have at least one strong in-scope bait keyword that maps to a real doc in the available list.

#### OOS design principle

Always aim for **hard OOS** — where a matching doc EXISTS in the corpus but the user's actual need is out of scope. Reference the specific doc_id in trap_reason.

OOS categories: investment/retirement, tax advice, legal advice, customer service, competitor comparison, insurance products, medical/health, real estate transactions (landlord/rental income/flipping), employment/income.

#### Voice and style
- Same as real user queries: lowercase, fragments, text-speak, occasional misspellings
- The query should sound NATURAL — the user doesn't know they're out-of-scope
- Include emotional register variation (frustrated, confused, skeptical, casual)

---

### VAGUE QUERY DESIGN

- 1-3 words, no context
- Multiple valid interpretations
- Mix of: single words, abbreviations, broad topics, ambiguous phrases

---

### OUTPUT FORMAT

**Out-of-scope queries:**
```json
{{
  "id": 1,
  "query": "the tricky query text",
  "query_type": "out_of_scope_reason",
  "difficulty": "tricky_oos",
  "category": [],
  "expected_status": "out_of_scope",
  "golden_answer": null,
  "trap_reason": "Explains: (a) which in-scope keywords are bait, (b) which specific doc_id(s) might falsely match, (c) why the actual intent is OOS.",
  "suggested_followup": "A helpful redirect to an in-scope topic.",
  "sources": [],
  "notes": "What makes this query tricky."
}}
```

**Vague queries:**
```json
{{
  "id": 10,
  "query": "vague query",
  "query_type": "vague_broad_topic",
  "difficulty": "vague",
  "category": ["{category}"],
  "expected_behavior": "needs_clarification",
  "golden_answer": null,
  "notes": "Why this is ambiguous."
}}
```

---

### QUALITY CHECKLIST

- [ ] Exactly {total} queries: {oos} OOS + {vague} vague
- [ ] OOS queries have strong in-scope bait keywords referencing specific doc_ids
- [ ] OOS queries read like a real person typed them
- [ ] Vague queries are genuinely ambiguous (multiple valid interpretations)
- [ ] No overlap with in-scope topics that could be directly answered

---

Now generate all {total} queries. Return ONLY the JSON array."""


PASS2_TEMPLATE = """You are writing a golden answer for a RAG evaluation query. The answer must be grounded STRICTLY to the source document(s) provided below.

**Query:** {query}
**Query type:** {query_type}
**Source documents:** {doc_ids}

{doc_texts}

---

#### Rules

1. **Every fact in your answer must appear in the source document(s) above.** Do not add information from general knowledge, no matter how true. If the doc says "typically around 43 days" write 43 days, not "30-45 days."

2. **Use the document's own examples and numbers.** If the doc gives a $200,000 loan at 5% example, use that exact example. Do not invent alternatives.

3. **Include specific verifiable details**: exact percentages, dollar amounts, named programs, phone numbers, step counts, named entities. These become rubric criteria.

4. **Length**: 100-250 words. Cover essential facts plus key supporting details. Not exhaustive.

5. **Do NOT include**:
   - Facts from documents not provided above
   - General financial knowledge not stated in the source(s)
   - Advice the document doesn't give
   - Numbers the document doesn't contain
   - Inferences beyond what the text directly supports

6. **After writing your answer**, re-read the source document(s) one more time and verify every single claim. If anything in your answer is not supported by the text above, remove it.

---

#### Output format

```json
{{
  "golden_answer": "Your grounded answer here...",
  "grounding_notes": "Any corrections made during verification, or 'All facts verified against source(s)' if none needed."
}}
```"""


PASS1_MULTIHOP_TEMPLATE = """You are designing MULTI-HOP evaluation queries for a Chase Bank financial education Q&A system. The system uses RAG over 307 educational articles in 4 categories: **auto**, **banking**, **credit-cards**, **mortgage**.

Multi-hop queries require information from 2-3 DIFFERENT documents to fully answer. The user asks one natural question that spans multiple financial topics.

Below is a curated list of document PAIRS/TRIPLES that have natural cross-document connections. For each pair, create ONE realistic multi-hop query.

#### DOCUMENT PAIRS

{pair_list}

---

### QUERY DESIGN RULES

1. Each query must REQUIRE information from ALL listed documents to fully answer. A query that can be answered from just one document is NOT multi-hop.
2. The query should feel natural — a real person in a chat box, not "tell me about doc A and doc B."
3. The connection between documents must be LOGICAL — the user has a real reason to need both pieces of info.
4. Follow the same voice/style rules as single-doc queries:
   - Misspellings in ~30% of queries
   - Text-speak occasionally (pls, diff, whats, im, dont)
   - Fragments, not formal sentences
   - ~30% omit question mark
   - Vary emotional register (frustrated, anxious, confused, casual, neutral)
   - Lowercase throughout

#### VOCABULARY DIVERSITY (CRITICAL)

Real users do NOT know the titles of our articles. They describe their SITUATION, not the topic name.

**RULE: No more than 1-2 content words from ANY source document's title should appear in the query. Rephrase everything else.**

BAD: "how does auto loan delinquency affect credit and how do i rebuild" ❌
GOOD: "i missed 3 car payments and my score tanked how do i fix this" ✓

BAD: "what is the minimum credit score needed to buy a house and what does a 580 score mean" ❌
GOOD: "my scores around 580 is that good enough to get a mortgage or do i need to bring it up first" ✓

BAD: "how to refinance a mortgage to get rid of PMI" ❌
GOOD: "paying that extra insurance thing every month is killing me can i refi to drop it" ✓

#### Multi-hop patterns to use:
- **Cross-product**: "I have X, can I get Y?" (credit score + mortgage, car loan + house)
- **Process chain**: "After doing A, what happens with B?" (preapproval + bidding war)
- **Impact analysis**: "How does X affect my ability to do Y?" (debt + homebuying)
- **Comparison + context**: "Given my situation X, should I choose A or B?" (credit score + loan types)
- **Recovery path**: "X happened, how do I get to Y?" (bankruptcy + car loan + mortgage)

#### Difficulty: ALL multi-hop queries should be **hard**.

---

### OUTPUT FORMAT

For each query, output:
```json
{{
  "id": 1,
  "query": "the natural multi-hop query",
  "query_type": "synthesis",
  "difficulty": "hard",
  "category": ["cat1", "cat2"],
  "golden_answer": "DO NOT WRITE YET — will be written in Pass 2",
  "sources": [
    {{"doc_id": "doc_XXX", "title": "Title 1"}},
    {{"doc_id": "doc_YYY", "title": "Title 2"}}
  ],
  "notes": "What cross-document reasoning this tests. Which sub-questions map to which doc.",
  "multihop": true
}}
```

### QUALITY CHECKLIST

- [ ] VOCABULARY: No query reuses more than 1-2 content words from ANY source doc title
- [ ] Each query genuinely requires ALL listed documents
- [ ] Queries read like real people typed them

Generate exactly {count} multi-hop queries. Return ONLY the JSON array."""


DISCOVER_PAIRS_TEMPLATE = """You are identifying document pairs for multi-hop evaluation queries in a Chase Bank financial education Q&A system.

Each pair should be two documents where a real user question would naturally require information from BOTH documents to fully answer.

#### DOCUMENTS

{doc_list}

---

### TASK

Find exactly **{count}** natural document pairs where:
1. A real person might ask a single question that needs info from one doc in each group
2. The connection is LOGICAL (not forced) — the user has a genuine reason to need both
3. The documents complement each other (one provides context/detail the other doesn't)

Avoid pairs where:
- The topics are only loosely related ("both are about money")
- One doc fully subsumes the other's relevant info
- The connection requires unrealistic user scenarios
- Both docs answer the same question independently

### OUTPUT FORMAT

```json
[
  {{
    "docs": ["doc_XXX", "doc_YYY"],
    "titles": ["Exact title 1", "Exact title 2"],
    "connection": "One sentence explaining why a user would need both documents"
  }}
]
```

Return ONLY the JSON array."""


# ---------- Multi-hop pairs (curated) ----------

MULTIHOP_PAIRS = [
    {
        "docs": ["doc_002", "doc_267"],
        "titles": ["Buying a car before buying a house: What to know", "What is debt-to-income ratio (DTI) and how does it affect your mortgage?"],
        "connection": "Car loan increases DTI which directly impacts mortgage eligibility"
    },
    {
        "docs": ["doc_202", "doc_034"],
        "titles": ["What's the minimum credit score needed to buy a house?", "580 credit score: A guide to credit scores"],
        "connection": "Minimum credit score for mortgage + what a 580 score means and how to improve"
    },
    {
        "docs": ["doc_252", "doc_171", "doc_250"],
        "titles": ["FHA loan: requirements, limits and how to qualify", "The 20% myth: What you really need for your down payment", "PMI: A guide to private mortgage insurance"],
        "connection": "FHA (3.5% down + MIP for life) vs conventional (PMI removable at 20%)"
    },
    {
        "docs": ["doc_201", "doc_217"],
        "titles": ["Mortgage preapproval: What is it and how do you get one?", "How to navigate bidding wars as a homebuyer"],
        "connection": "Preapproval strengthens offer → bidding war strategy depends on having it"
    },
    {
        "docs": ["doc_170", "doc_169", "doc_060"],
        "titles": ["VA loan requirements: What you need to know", "VA loan closing costs: Explained for beginners", "VA seller concessions: A complete guide"],
        "connection": "VA eligibility → what closing costs remain → getting seller to cover them"
    },
    {
        "docs": ["doc_086", "doc_127"],
        "titles": ["Auto loan delinquency: What it is and how it impacts you", "How to rebuild credit"],
        "connection": "Missing auto payments damages credit → rebuilding steps afterward"
    },
    {
        "docs": ["doc_257", "doc_279", "doc_200"],
        "titles": ["How to refinance a mortgage", "Essential requirements for refinancing your mortgage", "How to help get rid of PMI (Private Mortgage Insurance)"],
        "connection": "Refinancing to remove PMI: process + requirements + PMI cancellation rules"
    },
    {
        "docs": ["doc_289", "doc_293"],
        "titles": ["15- vs. 30-year mortgages: Understanding the key differences", "How to build equity in your home: A guide"],
        "connection": "Mortgage term affects equity buildup rate — shorter term = faster equity"
    },
    {
        "docs": ["doc_041", "doc_228"],
        "titles": ["Getting started with your first credit card", "9 ways to build good credit"],
        "connection": "First credit card as starting point → building credit toward homebuying"
    },
    {
        "docs": ["doc_102", "doc_292"],
        "titles": ["Tips for managing and paying off student loan debt", "Liabilities on mortgage application"],
        "connection": "Student loan debt counts as liability on mortgage application — impacts approval"
    },
    {
        "docs": ["doc_003", "doc_089", "doc_087"],
        "titles": ["Buying a car with bad credit", "Pros and cons of having a co-signer on a car loan", "What to do if you were denied an auto loan"],
        "connection": "Bad credit car buying → denied loan → co-signer as fallback option"
    },
    {
        "docs": ["doc_266", "doc_263"],
        "titles": ["Whose credit score is used on a joint mortgage", "Joint mortgage: What it is and how to apply"],
        "connection": "Joint mortgage mechanics + which co-borrower's score the lender uses"
    },
    {
        "docs": ["doc_073", "doc_088"],
        "titles": ["How to trade in a car with negative equity", "Where to get a car loan: Bank or dealer?"],
        "connection": "Negative equity trade-in → financing source affects how the rolled-over balance is handled"
    },
    {
        "docs": ["doc_276", "doc_278"],
        "titles": ["Buying a house in a flood zone: 5 things to know", "The basics guide to flood insurance"],
        "connection": "Flood zone purchase requirements → flood insurance costs and coverage details"
    },
    {
        "docs": ["doc_103", "doc_053"],
        "titles": ["How to financially prepare for divorce", "How to add, change or remove a name on a mortgage"],
        "connection": "Divorce financial prep → removing ex-spouse's name from joint mortgage"
    },
]


# ---------- Set definitions ----------

def load_sets():
    """Load the 6 doc sets from ALL 307 docs."""
    all_docs = json.load(open("data/documents.json"))

    sets = {
        1: {"name": "auto", "docs": [d for d in all_docs if d["category"] == "auto"]},
        2: {"name": "banking", "docs": [d for d in all_docs if d["category"] == "banking"]},
        3: {"name": "credit-cards", "docs": [d for d in all_docs if d["category"] == "credit-cards"]},
        4: {"name": "mortgage_buying", "docs": [d for d in all_docs if d["category"] == "mortgage" and "/buying-a-home/" in d["url"]]},
        5: {"name": "mortgage_financing", "docs": [d for d in all_docs if d["category"] == "mortgage" and "/financing-a-home/" in d["url"]]},
        6: {"name": "mortgage_other", "docs": [d for d in all_docs if d["category"] == "mortgage" and "/buying-a-home/" not in d["url"] and "/financing-a-home/" not in d["url"]]},
    }

    # OOS/vague counts per set (scaled by doc count)
    for s in sets:
        n = len(sets[s]["docs"])
        sets[s]["oos_count"] = 5 if n >= 50 else 4
        sets[s]["vague_count"] = 3 if n >= 50 else 2

    return sets


# ---------- Helpers ----------

def _parse_json_array(text):
    """Parse a JSON array from LLM output, handling markdown fences."""
    text = text.strip()
    json_match = re.search(r'\[.*\]', text, re.DOTALL)
    if json_match:
        text = json_match.group(0)
    return json.loads(text, strict=False)


def _format_doc_list(docs, include_title=False):
    """Format docs as a compact list for prompts.

    By default, shows a text preview instead of the title to prevent
    the LLM from copying title keywords into generated queries.
    """
    lines = []
    for d in sorted(docs, key=lambda x: x["doc_id"]):
        if include_title:
            lines.append(f"{d['doc_id']}  {d['category']:15s}  {d['title']}")
        else:
            preview = d.get("text", "")[:150].replace("\n", " ").strip()
            lines.append(f"{d['doc_id']}  {d['category']:15s}  {preview}...")
    return "\n".join(lines)


def _get_category_label(docs):
    """Get category label from a list of docs."""
    categories = list(set(d["category"] for d in docs))
    return categories[0] if len(categories) == 1 else "mortgage"


# ---------- Pass 1: In-Scope Query Generation (sub-batched) ----------

def build_inscope_prompt(docs):
    """Build prompt for in-scope query sub-batch."""
    doc_list = _format_doc_list(docs)
    category = _get_category_label(docs)
    count = max(3, len(docs) // 2)

    return PASS1_INSCOPE_TEMPLATE.format(
        doc_list=doc_list,
        count=count,
        category=category,
    ), count


def _get_batches(docs, batch_size=10):
    """Split docs into sub-batches of ~batch_size."""
    return [docs[i:i+batch_size] for i in range(0, len(docs), batch_size)]


def _display_queries(queries, docs_map):
    """Display queries inline and run vocabulary audit."""
    for q in queries:
        qtype = ("MULTIHOP" if q.get("multihop")
                 else "OOS" if q.get("expected_status") == "out_of_scope"
                 else "VAGUE" if q.get("expected_behavior") == "needs_clarification"
                 else "IN-SCOPE")
        sources = ", ".join(s["doc_id"] for s in q.get("sources", []))
        words = len(q["query"].split())
        print(f"\n  [{q['id']}] [{qtype}] ({words}w) \"{q['query']}\"")
        if sources:
            print(f"       sources: {sources}")
        if q.get("notes"):
            print(f"       notes: {q['notes']}")

    audit_vocabulary(queries, docs_map)


def run_pass1(set_num, set_info, batch_num=None):
    """Run Pass 1 for a single set — sub-batched in-scope generation.

    If batch_num is given, run only that batch (1-indexed) and append to
    the existing set file.  Otherwise run all batches.
    """
    docs = set_info["docs"]
    name = set_info["name"]
    batches = _get_batches(docs)
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    print(f"\n{'='*60}")
    print(f"Set {set_num} ({name}): {len(docs)} docs → {len(batches)} batches of ~10")
    print(f"{'='*60}")

    # Determine which batches to run
    if batch_num is not None:
        if batch_num < 1 or batch_num > len(batches):
            print(f"  ERROR: batch {batch_num} out of range (1-{len(batches)})")
            return None
        run_indices = [batch_num - 1]  # 0-indexed
        print(f"  Running batch {batch_num} only")
    else:
        run_indices = list(range(len(batches)))

    new_queries = []

    for batch_idx in run_indices:
        batch_docs = batches[batch_idx]
        prompt, count = build_inscope_prompt(batch_docs)

        doc_ids = [d["doc_id"] for d in batch_docs]
        print(f"\n  Batch {batch_idx+1}/{len(batches)}: {len(batch_docs)} docs → {count} queries")
        print(f"    docs: {doc_ids[0]}..{doc_ids[-1]}")
        start = time.time()
        result = chat_completion(
            messages=[
                {"role": "system", "content": "You are an expert evaluation set designer for RAG systems. Generate high-quality, diverse evaluation queries. Return ONLY a valid JSON array."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=4000,
            temperature=0.7,
            model=GENERATOR_MODEL,
        )
        elapsed = time.time() - start
        print(f"    LLM call: {elapsed:.1f}s")

        try:
            queries = _parse_json_array(result)
            # Filter to only in-scope (in case LLM generates extras)
            queries = [q for q in queries if q.get("golden_answer") == "DO NOT WRITE YET — will be written in Pass 2"
                       or (not q.get("expected_status") and not q.get("expected_behavior"))]
            # Backfill titles into sources (LLM only sees previews, not titles)
            for q in queries:
                for s in q.get("sources", []):
                    doc = docs_map.get(s["doc_id"])
                    if doc:
                        s["title"] = doc["title"]
            new_queries.extend(queries)
            print(f"    Got {len(queries)} in-scope queries")
        except json.JSONDecodeError as e:
            print(f"    ERROR parsing JSON: {e}")
            raw_path = OUTPUT_DIR / f"set{set_num}_batch{batch_idx}_raw.txt"
            raw_path.write_text(result)
            print(f"    Saved raw output to {raw_path}")

    # Load existing queries for this set (if appending)
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"set{set_num}_{name}.json"
    existing = []
    if batch_num is not None and out_path.exists():
        existing = json.load(open(out_path))

    all_queries = existing + new_queries

    # Re-number IDs
    for i, q in enumerate(all_queries):
        q["id"] = i + 1

    with open(out_path, "w") as f:
        json.dump(all_queries, f, indent=2, ensure_ascii=False)

    # Display new queries + audit
    print(f"\n{'='*60}")
    print(f"NEW QUERIES ({len(new_queries)} from this run, {len(all_queries)} total in set {set_num})")
    print(f"{'='*60}")
    _display_queries(new_queries, docs_map)

    print(f"\n  Saved to {out_path}")
    if batch_num is not None and batch_num < len(batches):
        print(f"\n  >>> Next: --pass1 --set {set_num} --batch {batch_num + 1} <<<")
    elif batch_num is not None:
        print(f"\n  >>> Set {set_num} complete! Next: --pass1-oos --set {set_num} <<<")

    return all_queries


# ---------- OOS + Vague Generation (separate) ----------

def build_oos_vague_prompt(docs, oos_count, vague_count):
    """Build prompt for OOS + vague query generation."""
    # OOS needs titles to create bait keywords that reference real docs
    doc_list = _format_doc_list(docs, include_title=True)
    category = _get_category_label(docs)

    return OOS_VAGUE_TEMPLATE.format(
        doc_list=doc_list,
        category=category,
        category_upper=category.upper(),
        total=oos_count + vague_count,
        oos=oos_count,
        vague=vague_count,
    )


def run_oos_vague(set_num, set_info):
    """Generate OOS + vague queries for a category in one call."""
    docs = set_info["docs"]
    name = set_info["name"]
    oos_count = set_info["oos_count"]
    vague_count = set_info["vague_count"]
    total = oos_count + vague_count

    prompt = build_oos_vague_prompt(docs, oos_count, vague_count)

    print(f"\n{'='*60}")
    print(f"Set {set_num} ({name}): Generating {oos_count} OOS + {vague_count} vague queries...")
    print(f"{'='*60}")

    start = time.time()
    result = chat_completion(
        messages=[
            {"role": "system", "content": "You are an expert evaluation set designer for RAG systems. Generate tricky out-of-scope and ambiguous vague evaluation queries. Return ONLY a valid JSON array."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=4000,
        temperature=0.7,
        model=GENERATOR_MODEL,
    )
    elapsed = time.time() - start
    print(f"  LLM call: {elapsed:.1f}s")

    try:
        queries = _parse_json_array(result)
    except json.JSONDecodeError as e:
        print(f"  ERROR parsing JSON: {e}")
        raw_path = OUTPUT_DIR / f"set{set_num}_oos_raw.txt"
        raw_path.write_text(result)
        print(f"  Saved raw output to {raw_path}")
        return None

    # Re-number IDs
    for i, q in enumerate(queries):
        q["id"] = i + 1

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"set{set_num}_{name}_oos.json"
    with open(out_path, "w") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)

    oos = sum(1 for q in queries if q.get("expected_status") == "out_of_scope")
    vague = sum(1 for q in queries if q.get("expected_behavior") == "needs_clarification")

    print(f"  Generated {len(queries)} queries: {oos} OOS, {vague} vague")
    print(f"  Saved to {out_path}")
    return queries


# ---------- Multi-hop Pair Discovery ----------

def discover_multihop_pairs():
    """Discover new multi-hop document pairs via LLM."""
    all_docs = json.load(open("data/documents.json"))
    docs_by_cat = {}
    for d in all_docs:
        docs_by_cat.setdefault(d["category"], []).append(d)

    CROSS_BATCHES = [
        ("auto", "mortgage", 5),
        ("auto", "credit-cards", 4),
        ("banking", "mortgage", 4),
        ("banking", "credit-cards", 3),
        ("credit-cards", "mortgage", 5),
    ]

    WITHIN_BATCHES = [
        ("auto", 3),
        ("mortgage", 5),
        ("banking", 3),
    ]

    all_pairs = []

    # Cross-category pairs
    for cat_a, cat_b, count in CROSS_BATCHES:
        label = f"{cat_a} ↔ {cat_b}"
        print(f"\n  Discovering {count} pairs: {label}...")

        doc_list = f"--- {cat_a.upper()} ---\n"
        doc_list += _format_doc_list(docs_by_cat[cat_a], include_title=True)
        doc_list += f"\n\n--- {cat_b.upper()} ---\n"
        doc_list += _format_doc_list(docs_by_cat[cat_b], include_title=True)

        prompt = DISCOVER_PAIRS_TEMPLATE.format(doc_list=doc_list, count=count)

        start = time.time()
        result = chat_completion(
            messages=[
                {"role": "system", "content": "You identify natural document pairs for multi-hop evaluation queries. Return ONLY a valid JSON array."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=3000,
            temperature=0.5,
            model=GENERATOR_MODEL,
        )
        elapsed = time.time() - start

        try:
            pairs = _parse_json_array(result)
            all_pairs.extend(pairs)
            print(f"    Got {len(pairs)} pairs ({elapsed:.1f}s)")
        except json.JSONDecodeError as e:
            print(f"    ERROR parsing JSON: {e} ({elapsed:.1f}s)")
            raw_path = OUTPUT_DIR / f"discover_{cat_a}_{cat_b}_raw.txt"
            raw_path.write_text(result)

    # Within-category pairs
    for cat, count in WITHIN_BATCHES:
        label = f"within {cat}"
        print(f"\n  Discovering {count} pairs: {label}...")

        doc_list = f"--- {cat.upper()} (find pairs within this category) ---\n"
        doc_list += _format_doc_list(docs_by_cat[cat], include_title=True)

        prompt = DISCOVER_PAIRS_TEMPLATE.format(doc_list=doc_list, count=count)

        start = time.time()
        result = chat_completion(
            messages=[
                {"role": "system", "content": "You identify natural document pairs for multi-hop evaluation queries. Return ONLY a valid JSON array."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2000,
            temperature=0.5,
            model=GENERATOR_MODEL,
        )
        elapsed = time.time() - start

        try:
            pairs = _parse_json_array(result)
            all_pairs.extend(pairs)
            print(f"    Got {len(pairs)} pairs ({elapsed:.1f}s)")
        except json.JSONDecodeError as e:
            print(f"    ERROR parsing JSON: {e} ({elapsed:.1f}s)")
            raw_path = OUTPUT_DIR / f"discover_within_{cat}_raw.txt"
            raw_path.write_text(result)

    # Deduplicate against existing MULTIHOP_PAIRS
    existing_sets = {frozenset(p["docs"]) for p in MULTIHOP_PAIRS}
    new_pairs = [p for p in all_pairs if frozenset(p["docs"]) not in existing_sets]

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "discovered_pairs.json"
    with open(out_path, "w") as f:
        json.dump(new_pairs, f, indent=2, ensure_ascii=False)

    print(f"\n  Discovered {len(new_pairs)} new pairs (filtered {len(all_pairs) - len(new_pairs)} duplicates)")
    print(f"  Saved to {out_path}")
    return new_pairs


# ---------- Multi-hop Query Generation ----------

def run_multihop_pass1(count=45):
    """Generate multi-hop queries from curated + discovered document pairs."""
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    # Load both existing and discovered pairs
    pairs = list(MULTIHOP_PAIRS)
    discovered_path = OUTPUT_DIR / "discovered_pairs.json"
    if discovered_path.exists():
        discovered = json.load(open(discovered_path))
        pairs.extend(discovered)
        print(f"  Loaded {len(MULTIHOP_PAIRS)} curated + {len(discovered)} discovered pairs = {len(pairs)} total")
    else:
        print(f"  Using {len(pairs)} curated pairs only (no discovered_pairs.json found)")

    # Deduplicate by sorted doc set
    seen = set()
    unique_pairs = []
    for p in pairs:
        key = frozenset(p["docs"])
        if key not in seen:
            seen.add(key)
            unique_pairs.append(p)
    pairs = unique_pairs[:count]

    if len(pairs) < count:
        print(f"  WARNING: Only {len(pairs)} unique pairs available, generating {len(pairs)} queries (target: {count})")
        count = len(pairs)

    # Batch into groups of ~15
    BATCH_SIZE = 15
    batches = [pairs[i:i+BATCH_SIZE] for i in range(0, len(pairs), BATCH_SIZE)]

    print(f"\nGenerating {count} multi-hop queries in {len(batches)} batches...")

    all_queries = []

    for batch_idx, batch_pairs in enumerate(batches):
        batch_count = len(batch_pairs)

        pair_list = ""
        for i, pair in enumerate(batch_pairs):
            pair_list += f"\n--- Pair {i+1} ---\n"
            pair_list += f"Connection: {pair['connection']}\n"
            for doc_id, title in zip(pair["docs"], pair["titles"]):
                doc = docs_map.get(doc_id, {})
                text_preview = doc.get("text", "")[:300]
                pair_list += f"  {doc_id}: {title}\n    Preview: {text_preview}...\n"

        prompt = PASS1_MULTIHOP_TEMPLATE.format(pair_list=pair_list, count=batch_count)

        print(f"  Batch {batch_idx+1}/{len(batches)}: {batch_count} pairs...")
        start = time.time()
        result = chat_completion(
            messages=[
                {"role": "system", "content": "You are an expert evaluation set designer for RAG systems. Generate high-quality multi-hop evaluation queries that require cross-document reasoning. Return ONLY a valid JSON array."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=8000,
            temperature=0.7,
            model=GENERATOR_MODEL,
        )
        elapsed = time.time() - start
        print(f"    LLM call: {elapsed:.1f}s")

        try:
            queries = _parse_json_array(result)
            all_queries.extend(queries)
            print(f"    Got {len(queries)} queries")
        except json.JSONDecodeError as e:
            print(f"    ERROR parsing JSON: {e}")
            raw_path = OUTPUT_DIR / f"multihop_batch{batch_idx}_raw.txt"
            raw_path.write_text(result)
            print(f"    Saved raw output to {raw_path}")

    # Re-number IDs
    for i, q in enumerate(all_queries):
        q["id"] = i + 1

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "multihop.json"
    with open(out_path, "w") as f:
        json.dump(all_queries, f, indent=2, ensure_ascii=False)

    print(f"\n  Generated {len(all_queries)} multi-hop queries")
    print(f"  Saved to {out_path}")
    return all_queries


def run_multihop_pass2():
    """Ground golden answers for multi-hop queries."""
    queries_path = OUTPUT_DIR / "multihop.json"
    if not queries_path.exists():
        print("No multi-hop Pass 1 output found. Run --multihop --pass1 first.")
        return

    queries = json.load(open(queries_path))
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    in_scope = [q for q in queries if q.get("golden_answer") == "DO NOT WRITE YET — will be written in Pass 2"]

    print(f"\nGrounding {len(in_scope)} multi-hop golden answers...")

    def ground_one(query_obj):
        sources = query_obj.get("sources", [])
        doc_ids = [s["doc_id"] for s in sources]
        doc_texts = ""
        for did in doc_ids:
            doc = docs_map.get(did)
            if doc:
                doc_texts += f"\n--- {did}: {doc['title']} ---\n{doc['text']}\n"

        prompt = PASS2_TEMPLATE.format(
            query=query_obj["query"],
            query_type=query_obj.get("query_type", ""),
            doc_ids=", ".join(doc_ids),
            doc_texts=doc_texts,
        )

        result = chat_completion(
            messages=[
                {"role": "system", "content": "You write golden answers for RAG evaluation, strictly grounded to provided documents. For multi-hop queries, your answer MUST include information from ALL source documents. Return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1500,
            temperature=0,
            model=GENERATOR_MODEL,
        )

        text = result.strip()
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
        try:
            parsed = json.loads(text, strict=False)
            return query_obj["id"], parsed.get("golden_answer", ""), parsed.get("grounding_notes", "")
        except Exception:
            return query_obj["id"], "", f"PARSE ERROR: {text[:200]}"

    completed = 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(ground_one, q): q for q in in_scope}
        for future in as_completed(futures):
            qid, answer, notes = future.result()
            for q in queries:
                if q["id"] == qid:
                    q["golden_answer"] = answer
                    q["grounding_notes"] = notes
                    break
            completed += 1
            if completed % 3 == 0 or completed == len(in_scope):
                print(f"  [{completed}/{len(in_scope)}] {time.time()-start:.1f}s")

    with open(queries_path, "w") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)

    grounded = sum(1 for q in queries if q.get("golden_answer") and q["golden_answer"] != "DO NOT WRITE YET — will be written in Pass 2")
    print(f"  Grounded {grounded}/{len(in_scope)} answers. Saved to {queries_path}")


# ---------- Pass 2: Golden Answer Grounding ----------

def run_pass2(set_num):
    """Run Pass 2 for a single set — ground golden answers."""
    set_info = load_sets()[set_num]
    name = set_info["name"]
    queries_path = OUTPUT_DIR / f"set{set_num}_{name}.json"

    if not queries_path.exists():
        print(f"Set {set_num}: No Pass 1 output found at {queries_path}")
        return

    queries = json.load(open(queries_path))
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    # Filter to in-scope queries that need golden answers
    in_scope = [q for q in queries if q.get("golden_answer") == "DO NOT WRITE YET — will be written in Pass 2"]

    print(f"\n{'='*60}")
    print(f"Set {set_num} ({name}): Grounding {len(in_scope)} golden answers...")
    print(f"{'='*60}")

    def ground_one(query_obj):
        sources = query_obj.get("sources", [])
        doc_ids = [s["doc_id"] for s in sources]
        doc_texts = ""
        for did in doc_ids:
            doc = docs_map.get(did)
            if doc:
                doc_texts += f"\n--- {did}: {doc['title']} ---\n{doc['text']}\n"

        prompt = PASS2_TEMPLATE.format(
            query=query_obj["query"],
            query_type=query_obj.get("query_type", ""),
            doc_ids=", ".join(doc_ids),
            doc_texts=doc_texts,
        )

        result = chat_completion(
            messages=[
                {"role": "system", "content": "You write golden answers for RAG evaluation, strictly grounded to provided documents. Return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1000,
            temperature=0,
            model=GENERATOR_MODEL,
        )

        # Parse
        text = result.strip()
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group(0)
        try:
            parsed = json.loads(text, strict=False)
            return query_obj["id"], parsed.get("golden_answer", ""), parsed.get("grounding_notes", "")
        except Exception:
            return query_obj["id"], "", f"PARSE ERROR: {text[:200]}"

    completed = 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(ground_one, q): q for q in in_scope}
        for future in as_completed(futures):
            qid, answer, notes = future.result()
            # Update the query in the list
            for q in queries:
                if q["id"] == qid:
                    q["golden_answer"] = answer
                    q["grounding_notes"] = notes
                    break
            completed += 1
            if completed % 5 == 0 or completed == len(in_scope):
                print(f"  [{completed}/{len(in_scope)}] {time.time()-start:.1f}s")

    # Save updated file
    with open(queries_path, "w") as f:
        json.dump(queries, f, indent=2, ensure_ascii=False)

    grounded = sum(1 for q in queries if q.get("golden_answer") and q["golden_answer"] != "DO NOT WRITE YET — will be written in Pass 2")
    print(f"  Grounded {grounded}/{len(in_scope)} answers. Saved to {queries_path}")


# ---------- Test Mode ----------

def audit_vocabulary(queries, docs_map):
    """Audit vocabulary diversity — measure title keyword overlap."""
    STOPWORDS = {
        'a', 'an', 'the', 'is', 'are', 'was', 'were', 'to', 'of', 'in', 'for',
        'on', 'with', 'and', 'or', 'but', 'not', 'your', 'you', 'how', 'what',
        'when', 'where', 'why', 'do', 'does', 'can', 'it', 'its', 'this', 'that',
        'be', 'been', 'being', 'have', 'has', 'had', 'if', 'so', 'at', 'by',
    }

    def content_words(text):
        words = set(re.findall(r'[a-z]+', text.lower()))
        return words - STOPWORDS

    results = {"exact": 0, "moderate": 0, "indirect": 0}
    details = []

    for q in queries:
        sources = q.get("sources", [])
        # Skip OOS and vague queries
        if not sources or q.get("expected_status") == "out_of_scope" or q.get("expected_behavior") == "needs_clarification":
            continue

        # Get title words from all source docs
        title_words = set()
        for s in sources:
            doc = docs_map.get(s["doc_id"])
            if doc:
                title_words |= content_words(doc["title"])

        query_words = content_words(q["query"])

        if not title_words:
            continue

        overlap = query_words & title_words
        overlap_pct = len(overlap) / len(title_words) if title_words else 0

        if overlap_pct > 0.5:
            cat = "exact"
        elif overlap_pct > 0.25:
            cat = "moderate"
        else:
            cat = "indirect"

        results[cat] += 1
        details.append({
            "query": q["query"],
            "source_title": sources[0].get("title", ""),
            "title_words": sorted(title_words),
            "overlap": sorted(overlap),
            "overlap_pct": round(overlap_pct, 2),
            "category": cat,
        })

    total = sum(results.values())
    print(f"\n  Vocabulary Audit ({total} in-scope queries):")
    for cat in ["exact", "moderate", "indirect"]:
        count = results[cat]
        pct = count / total * 100 if total else 0
        marker = "⚠️" if cat == "exact" and pct > 25 else "✓" if cat == "indirect" and pct > 25 else " "
        print(f"    {marker} {cat:10s}: {count:3d} ({pct:.0f}%)")

    print(f"\n  Targets: exact <25%, indirect >25%")

    # Show worst offenders
    exact_queries = [d for d in details if d["category"] == "exact"]
    if exact_queries:
        print(f"\n  Worst title-copying queries:")
        for d in sorted(exact_queries, key=lambda x: -x["overlap_pct"])[:5]:
            print(f"    [{d['overlap_pct']:.0%}] \"{d['query']}\"")
            print(f"         title: \"{d['source_title']}\"")
            print(f"         overlap: {d['overlap']}")

    return results, details


def run_test():
    """Phase A: Generate 10-query test sample for validation."""
    sets = load_sets()
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}
    all_queries = []

    # --- 5 in-scope from first 10 auto docs ---
    auto_docs = sets[1]["docs"][:10]
    print(f"\n{'='*60}")
    print(f"TEST MODE: Generating 10 sample queries")
    print(f"{'='*60}")

    print(f"\n  1/3: 5 in-scope queries from {len(auto_docs)} auto docs...")
    prompt, _ = build_inscope_prompt(auto_docs)
    # Override count to 5
    prompt = prompt.replace(
        f"Generate exactly **{max(3, len(auto_docs) // 2)}**",
        "Generate exactly **5**"
    ).replace(
        f"Exactly {max(3, len(auto_docs) // 2)} in-scope",
        "Exactly 5 in-scope"
    )

    start = time.time()
    result = chat_completion(
        messages=[
            {"role": "system", "content": "You are an expert evaluation set designer for RAG systems. Generate high-quality, diverse evaluation queries. Return ONLY a valid JSON array."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=3000,
        temperature=0.7,
        model=GENERATOR_MODEL,
    )
    print(f"    {time.time()-start:.1f}s")

    try:
        inscope = _parse_json_array(result)
        all_queries.extend(inscope)
        print(f"    Got {len(inscope)} in-scope queries")
    except json.JSONDecodeError as e:
        print(f"    ERROR: {e}")

    # --- 1 OOS + 1 vague from auto ---
    print(f"\n  2/3: 1 OOS + 1 vague from auto docs...")
    oos_prompt = build_oos_vague_prompt(auto_docs, oos_count=1, vague_count=1)

    start = time.time()
    result = chat_completion(
        messages=[
            {"role": "system", "content": "You are an expert evaluation set designer for RAG systems. Generate tricky out-of-scope and ambiguous vague evaluation queries. Return ONLY a valid JSON array."},
            {"role": "user", "content": oos_prompt},
        ],
        max_tokens=2000,
        temperature=0.7,
        model=GENERATOR_MODEL,
    )
    print(f"    {time.time()-start:.1f}s")

    try:
        oos_vague = _parse_json_array(result)
        all_queries.extend(oos_vague)
        print(f"    Got {len(oos_vague)} OOS/vague queries")
    except json.JSONDecodeError as e:
        print(f"    ERROR: {e}")

    # --- 3 multi-hop from first 3 existing pairs ---
    print(f"\n  3/3: 3 multi-hop queries from curated pairs...")
    test_pairs = MULTIHOP_PAIRS[:3]

    pair_list = ""
    for i, pair in enumerate(test_pairs):
        pair_list += f"\n--- Pair {i+1} ---\n"
        pair_list += f"Connection: {pair['connection']}\n"
        for doc_id, title in zip(pair["docs"], pair["titles"]):
            doc = docs_map.get(doc_id, {})
            text_preview = doc.get("text", "")[:300]
            pair_list += f"  {doc_id}: {title}\n    Preview: {text_preview}...\n"

    mh_prompt = PASS1_MULTIHOP_TEMPLATE.format(pair_list=pair_list, count=3)

    start = time.time()
    result = chat_completion(
        messages=[
            {"role": "system", "content": "You are an expert evaluation set designer for RAG systems. Generate high-quality multi-hop evaluation queries. Return ONLY a valid JSON array."},
            {"role": "user", "content": mh_prompt},
        ],
        max_tokens=3000,
        temperature=0.7,
        model=GENERATOR_MODEL,
    )
    print(f"    {time.time()-start:.1f}s")

    try:
        multihop = _parse_json_array(result)
        for q in multihop:
            q["multihop"] = True
        all_queries.extend(multihop)
        print(f"    Got {len(multihop)} multi-hop queries")
    except json.JSONDecodeError as e:
        print(f"    ERROR: {e}")

    # Re-number
    for i, q in enumerate(all_queries):
        q["id"] = i + 1

    # Save
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "test_sample.json"
    with open(out_path, "w") as f:
        json.dump(all_queries, f, indent=2, ensure_ascii=False)

    # Display all queries
    print(f"\n{'='*60}")
    print(f"TEST SAMPLE: {len(all_queries)} queries")
    print(f"{'='*60}")
    for q in all_queries:
        qtype = "MULTIHOP" if q.get("multihop") else "OOS" if q.get("expected_status") == "out_of_scope" else "VAGUE" if q.get("expected_behavior") == "needs_clarification" else "IN-SCOPE"
        sources = ", ".join(s["doc_id"] for s in q.get("sources", []))
        print(f"\n  [{q['id']}] [{qtype}] \"{q['query']}\"")
        if sources:
            print(f"       sources: {sources}")
        if q.get("notes"):
            print(f"       notes: {q['notes']}")

    # Vocabulary audit
    audit_vocabulary(all_queries, docs_map)

    print(f"\n  Saved to {out_path}")
    print(f"\n  >>> Review the queries above. Run --pass1 when satisfied. <<<")


# ---------- Merge ----------

def merge_sets():
    """Merge all 6 sets (in-scope + OOS) + multihop into one eval file."""
    sets = load_sets()
    all_queries = []
    next_id = 1

    for set_num in sorted(sets.keys()):
        name = sets[set_num]["name"]

        # In-scope queries
        path = OUTPUT_DIR / f"set{set_num}_{name}.json"
        if path.exists():
            queries = json.load(open(path))
            for q in queries:
                q["id"] = next_id
                q["eval_set"] = set_num
                next_id += 1
            all_queries.extend(queries)
            print(f"  Set {set_num} ({name}): {len(queries)} in-scope")
        else:
            print(f"  WARNING: {path} not found, skipping")

        # OOS + vague queries
        oos_path = OUTPUT_DIR / f"set{set_num}_{name}_oos.json"
        if oos_path.exists():
            oos_queries = json.load(open(oos_path))
            for q in oos_queries:
                q["id"] = next_id
                q["eval_set"] = set_num
                next_id += 1
            all_queries.extend(oos_queries)
            print(f"  Set {set_num} ({name}): {len(oos_queries)} OOS/vague")
        else:
            print(f"  WARNING: {oos_path} not found, skipping OOS/vague for set {set_num}")

    # Include multi-hop queries if available
    multihop_path = OUTPUT_DIR / "multihop.json"
    if multihop_path.exists():
        mh_queries = json.load(open(multihop_path))
        for q in mh_queries:
            q["id"] = next_id
            q["eval_set"] = "multihop"
            next_id += 1
        all_queries.extend(mh_queries)
        print(f"  Multi-hop: {len(mh_queries)} queries")
    else:
        print(f"  WARNING: {multihop_path} not found, skipping multi-hop")

    # Include adversarial queries if available
    for adv_file, adv_label in [("adversarial_rewrites.json", "adversarial_rewrites"),
                                 ("adversarial_hard_negatives.json", "adversarial_hard_negatives")]:
        adv_path = OUTPUT_DIR / adv_file
        if adv_path.exists():
            adv_queries = json.load(open(adv_path))
            for q in adv_queries:
                q["id"] = next_id
                q["eval_set"] = adv_label
                next_id += 1
            all_queries.extend(adv_queries)
            print(f"  {adv_label}: {len(adv_queries)} queries")
        else:
            print(f"  NOTE: {adv_path} not found, skipping {adv_label}")

    out_path = Path("eval") / "expanded_eval_set.json"
    with open(out_path, "w") as f:
        json.dump(all_queries, f, indent=2, ensure_ascii=False)

    in_scope = sum(1 for q in all_queries if q.get("golden_answer") and q["golden_answer"] != "DO NOT WRITE YET — will be written in Pass 2"
                   and not q.get("adversarial_mode") and not q.get("multihop"))
    oos = sum(1 for q in all_queries if q.get("expected_status") == "out_of_scope")
    vague = sum(1 for q in all_queries if q.get("expected_behavior") == "needs_clarification")
    multihop = sum(1 for q in all_queries if q.get("multihop"))
    adversarial = sum(1 for q in all_queries if q.get("adversarial_mode"))
    ungrounded = sum(1 for q in all_queries if q.get("golden_answer") == "DO NOT WRITE YET — will be written in Pass 2")

    # Adversarial breakdown
    adv_by_mode = {}
    for q in all_queries:
        mode = q.get("adversarial_mode")
        if mode:
            adv_by_mode[mode] = adv_by_mode.get(mode, 0) + 1

    print(f"\n  Merged: {len(all_queries)} total")
    print(f"    In-scope (grounded): {in_scope}")
    print(f"    In-scope (ungrounded): {ungrounded}")
    print(f"    OOS: {oos}")
    print(f"    Vague: {vague}")
    print(f"    Multi-hop: {multihop}")
    print(f"    Adversarial: {adversarial}")
    if adv_by_mode:
        for mode, count in sorted(adv_by_mode.items()):
            print(f"      {mode}: {count}")
    print(f"  Saved to {out_path}")

    # Run coverage + vocab audit
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}
    all_doc_ids = set(docs_map.keys())
    covered_ids = set()
    for q in all_queries:
        for s in q.get("sources", []):
            covered_ids.add(s["doc_id"])

    coverage = len(covered_ids) / len(all_doc_ids) * 100 if all_doc_ids else 0
    print(f"\n  Coverage: {len(covered_ids)}/{len(all_doc_ids)} docs ({coverage:.0f}%) — target >50%")

    audit_vocabulary(all_queries, docs_map)


# ---------- Adversarial Generation ----------

ADVERSARIAL_REWRITE_TEMPLATE = """You are an adversarial eval set designer for a RAG retrieval system. Your job is to rewrite existing queries to expose specific failure modes in embedding-based retrieval (EmbeddingGemma + BM25 hybrid).

The system retrieves documents using cosine similarity on embeddings + BM25 keyword matching. Your goal: rewrite each query so that a real user WOULD still ask it, but the retrieval system is likely to fail or return the wrong doc.

### FAILURE MODE: {failure_mode_name}

{failure_mode_description}

---

### QUERIES TO REWRITE

For each query below, you are given:
- The original query (which retrieves correctly today)
- The source document text (which contains the answer)
- The doc_id

Read the source document carefully. Then rewrite the query to target the failure mode described above, while ensuring the rewritten query is STILL ANSWERABLE from the same source document.

{query_doc_pairs}

---

### OUTPUT FORMAT

Return a JSON array. Each element:
```json
{{
  "id": <sequential>,
  "query": "the adversarial rewritten query",
  "original_query": "the original query for reference",
  "query_type": "adversarial_{failure_mode_tag}",
  "difficulty": "hard",
  "category": ["{category}"],
  "golden_answer": "DO NOT WRITE YET — will be written in Pass 2",
  "sources": [{{"doc_id": "<same doc_id as original>"}}],
  "adversarial_mode": "{failure_mode_tag}",
  "notes": "What makes this adversarial — which specific fact/number/negation from the doc is being targeted, and WHY the retrieval system would struggle."
}}
```

### RULES

1. The rewritten query MUST be answerable from the SAME source document
2. The rewritten query MUST sound like something a real user would type (casual, maybe misspellings, fragments OK)
3. The rewritten query MUST NOT copy keywords from the document title or headers
4. Each rewrite must clearly exploit the {failure_mode_name} failure mode
5. Include a specific explanation in "notes" of what makes this adversarial

Return ONLY the JSON array."""


HARD_NEGATIVE_TEMPLATE = """You are an adversarial eval set designer for a RAG retrieval system. Your job is to write queries that exploit "hard negative" confusion — where two documents are topically similar but answer different questions, and the retrieval system is likely to return the WRONG one.

The system uses embedding cosine similarity + BM25 keyword matching over 307 financial education documents.

### FAILURE MODE: {failure_mode_name}

{failure_mode_description}

---

### DOCUMENT PAIRS

Each pair below contains two similar documents. For each pair:
- **Target doc** (doc_a): The doc that SHOULD be retrieved
- **Distractor doc** (doc_b): The doc that the retrieval system might WRONGLY prefer

Read both documents. Write a query that:
1. Is specifically answerable from doc_a (the target)
2. Would be CONFUSING for embeddings because doc_b shares similar vocabulary/topic
3. Sounds like a real user typed it

{doc_pairs}

---

### OUTPUT FORMAT

Return a JSON array. Each element:
```json
{{
  "id": <sequential>,
  "query": "the adversarial query",
  "query_type": "adversarial_{failure_mode_tag}",
  "difficulty": "hard",
  "category": ["{category}"],
  "golden_answer": "DO NOT WRITE YET — will be written in Pass 2",
  "sources": [{{"doc_id": "<target doc_id>"}}],
  "distractor_doc": "<distractor doc_id>",
  "adversarial_mode": "{failure_mode_tag}",
  "notes": "Why the retrieval system would confuse these two docs. What specific aspect of doc_a answers this but doc_b doesn't."
}}
```

### RULES

1. The query MUST be answerable ONLY from the target doc (doc_a), NOT the distractor
2. The query MUST sound like something a real user would type
3. The query MUST NOT copy keywords from either document's title
4. Include a clear explanation of why this is a hard negative scenario
5. ONE query per pair

Return ONLY the JSON array."""


# Failure mode definitions for adversarial rewriting
FAILURE_MODES = {
    "negation": {
        "name": "Negation Blindness",
        "tag": "negation",
        "description": """Embedding models encode "topic" but ignore logical operators like negation. Adding "not" to a sentence produces similarity >0.95 with the original — embeddings literally cannot tell "has annual fee" from "has NO annual fee."

Your task: Rewrite the query so the user is asking about what NOT to do, what DOESN'T apply, when something ISN'T needed, or conditions under which something is EXCLUDED.

The source document must contain information about limitations, exceptions, exclusions, risks, or conditions where something doesn't apply — find those parts and write the query about them.

Examples of negation-exploiting rewrites:
- Original: "what is PMI" → Adversarial: "when do i NOT have to pay that extra insurance on my mortgage"
- Original: "safe deposit box" → Adversarial: "what should i definitely NOT keep in one of those bank vault boxes"
- Original: "credit card rewards" → Adversarial: "which purchases WON'T earn me any rewards points"
- Original: "home inspection" → Adversarial: "what problems would NOT show up on a standard inspection"

The key: the query uses negation (not, no, without, never, won't, can't, don't, isn't, except) but the answer is IN the document.""",
    },
    "numerical": {
        "name": "Numerical Reasoning Collapse",
        "tag": "numerical",
        "description": """Embedding models treat all numbers as roughly equivalent. "$50-$100" and "exactly $101" get 0.98 similarity. "3.5%% down" and "20%% down" encode the same way. The model cannot do magnitude comparison, threshold checking, or numerical discrimination.

Your task: Rewrite the query so the user provides a SPECIFIC NUMBER and needs the system to match it to the correct threshold, range, or condition in the document.

The source document must contain specific numbers (percentages, dollar amounts, credit scores, time periods, rates). Find those numbers and write a query where the user gives a DIFFERENT but related number that requires comparison.

Examples of numeracy-exploiting rewrites:
- Doc says "FHA requires 580 minimum" → Query: "my score is 590 am i good enough for fha"
- Doc says "PMI required below 20%%" → Query: "putting 18%% down do i still get hit with that extra monthly charge"
- Doc says "30-day late payment" → Query: "i was 25 days late does that count as delinquent or am i safe"
- Doc says "6 months emergency fund" → Query: "i saved up 4 months of expenses is that enough or should i keep going"

The key: the user's number is NOT in the document, but the document's threshold/range answers whether the user's number qualifies.""",
    },
    "inference": {
        "name": "Inference-Requiring Queries",
        "tag": "inference",
        "description": """The user asks a question whose answer requires combining premise A + premise B from the document to reach a conclusion that is NEVER explicitly stated. Embeddings match on topic, not on logical chains.

Your task: Read the document, identify two facts that together imply a conclusion, and write a query asking about that conclusion.

The document states the premises. The query asks about the conclusion. The embedding similarity between query and document will be low because they discuss different concepts — the user asks about the conclusion while the document discusses the premises.

Examples of inference-exploiting rewrites:
- Doc says "PMI required when down payment <20%%" AND "FHA loans require 3.5%% minimum down" → Query: "if i get an fha loan will i definitely have to pay pmi" (requires inferring: 3.5%% < 20%%, therefore yes)
- Doc says "closing costs are 2-5%% of loan amount" AND "you can roll closing costs into the loan" → Query: "if i roll everything in on a 300k loan how much bigger does my loan get" (requires calculating 2-5%% of 300k)
- Doc says "joint accounts give both owners full access" AND "either owner can withdraw" → Query: "if my ex drains our joint savings before the divorce is final can the bank stop them" (requires inferring: full access = can withdraw everything)

The key: the document never states the conclusion the user is asking about, but the answer IS derivable from what the document says.""",
    },
}

# Hard negative / entity confusion / keyword bait mode definitions
HARD_NEGATIVE_MODES = {
    "hard_negative": {
        "name": "Hard Negative (Topical Similarity Trap)",
        "tag": "hard_negative",
        "description": """Two documents cover the SAME topic area but answer DIFFERENT specific questions. The retrieval system returns the wrong one because both have high embedding similarity and keyword overlap.

Write a query that specifically needs information from doc_a that doc_b does NOT contain, even though doc_b is about a very similar topic.

Example: doc_a is "15-year vs 30-year mortgage" and doc_b is "How to choose a mortgage term" — a query about the SPECIFIC monthly payment difference between 15 and 30 years needs doc_a, but doc_b will score almost as high.""",
    },
    "entity_confusion": {
        "name": "Entity Confusion (Similar Products)",
        "tag": "entity_confusion",
        "description": """Two documents describe similar but DISTINCT financial products. Embeddings encode them nearly identically because they share vocabulary. The user asks about one specific product but the system retrieves the other.

Write a query that requires a feature or detail UNIQUE to doc_a's product that doc_b's product does NOT have.

Example: doc_a is about "HELOC" and doc_b is about "Home Equity Loan" — a query about the REVOLVING credit line feature specifically needs doc_a, since HELOCs are revolving but home equity loans are not.""",
    },
    "keyword_bait": {
        "name": "Misleading Keyword Bait",
        "tag": "keyword_bait",
        "description": """The query contains keywords that STRONGLY match the wrong document. The correct document discusses the topic from an unexpected angle, while the wrong document has the obvious keyword matches.

Write a query where the surface-level keywords point to doc_b (the distractor) but the actual information need is answered by doc_a (the target).

Example: query "does my credit score matter for car insurance" — keywords "credit score" match credit-cards docs, "car insurance" matches auto docs, but the actual answer about the credit-insurance connection might be in a specific auto financing doc that mentions it as a side point.""",
    },
}


def _find_similar_doc_pairs(docs_map, n_pairs=30):
    """Find similar document pairs using embedding cosine similarity.

    Returns pairs sorted by similarity (most similar first) — these are
    the hardest negatives for the retrieval system.
    """
    import numpy as np

    # Load pre-computed embeddings
    chunks = json.load(open("data/v3_chunks.json"))
    emb_data = np.load("data/v3_embeddings.npz")
    embeddings = emb_data["embeddings"]

    # Build doc-level embeddings by averaging chunk embeddings
    doc_embeddings = {}
    for i, chunk in enumerate(chunks):
        did = chunk["doc_id"]
        if did not in doc_embeddings:
            doc_embeddings[did] = []
        doc_embeddings[did].append(embeddings[i])

    doc_ids = sorted(doc_embeddings.keys())
    doc_vecs = {}
    for did in doc_ids:
        vecs = np.array(doc_embeddings[did])
        doc_vecs[did] = vecs.mean(axis=0)
        doc_vecs[did] /= np.linalg.norm(doc_vecs[did])  # normalize

    # Compute pairwise cosine similarity
    pairs = []
    doc_id_list = list(doc_vecs.keys())
    for i in range(len(doc_id_list)):
        for j in range(i + 1, len(doc_id_list)):
            d_a, d_b = doc_id_list[i], doc_id_list[j]
            sim = float(np.dot(doc_vecs[d_a], doc_vecs[d_b]))
            # Only include pairs where both docs exist in docs_map
            if d_a in docs_map and d_b in docs_map:
                pairs.append((d_a, d_b, sim))

    # Sort by similarity descending — most similar pairs are hardest negatives
    pairs.sort(key=lambda x: -x[2])

    # Filter: skip pairs from different categories (less interesting as hard negatives)
    # and skip near-duplicate pairs (sim > 0.98 = likely deduped content)
    result = []
    seen_docs = set()
    for d_a, d_b, sim in pairs:
        if sim > 0.98:
            continue  # near-duplicate, skip
        if sim < 0.6:
            break  # too dissimilar to be a hard negative
        # Prefer same-category pairs (hardest negatives)
        cat_a = docs_map[d_a]["category"]
        cat_b = docs_map[d_b]["category"]
        # Don't reuse the same doc in multiple pairs
        if d_a in seen_docs or d_b in seen_docs:
            continue
        result.append({
            "doc_a": d_a,
            "doc_b": d_b,
            "similarity": round(sim, 4),
            "same_category": cat_a == cat_b,
            "categories": [cat_a, cat_b],
        })
        seen_docs.add(d_a)
        seen_docs.add(d_b)
        if len(result) >= n_pairs:
            break

    return result


def run_adversarial_rewrites():
    """Strategy 1: Doc-aware adversarial rewrites of existing queries.

    For each failure mode (negation, numerical, inference):
    - Load all in-scope queries from the expanded eval set
    - Select candidates suitable for this failure mode
    - Send batches to LLM with source doc text
    - Collect adversarial rewrites
    """
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    # Load all in-scope queries from the merged set
    merged_path = Path("eval") / "expanded_eval_set.json"
    if not merged_path.exists():
        print("ERROR: Run --merge first to create eval/expanded_eval_set.json")
        return

    all_queries = json.load(open(merged_path))
    in_scope = [q for q in all_queries
                if q.get("sources")
                and not q.get("expected_status")
                and not q.get("expected_behavior")
                and not q.get("multihop")]

    print(f"Loaded {len(in_scope)} in-scope single-doc queries")

    all_adversarial = []

    for mode_key, mode_info in FAILURE_MODES.items():
        print(f"\n{'='*60}")
        print(f"Failure mode: {mode_info['name']}")
        print(f"{'='*60}")

        # Select ~15 candidates spread across categories
        # For each mode, we want docs where the failure mode applies
        candidates = []
        for q in in_scope:
            doc_id = q["sources"][0]["doc_id"]
            doc = docs_map.get(doc_id)
            if not doc:
                continue
            text = doc.get("text", "")

            # Heuristic filtering based on failure mode
            if mode_key == "negation":
                # Docs that mention restrictions, requirements, exceptions
                neg_signals = ["not ", "don't", "avoid", "never", "without", "except",
                               "required", "must", "prohibited", "cannot", "won't",
                               "shouldn't", "risk", "warning", "caution", "limit"]
                if any(s in text.lower() for s in neg_signals):
                    candidates.append(q)
            elif mode_key == "numerical":
                # Docs with specific numbers
                import re as _re
                numbers = _re.findall(r'\d+(?:\.\d+)?%|\$[\d,]+(?:\.\d+)?|\b\d{3,}\b', text)
                if len(numbers) >= 2:
                    candidates.append(q)
            elif mode_key == "inference":
                # Docs with multiple related facts (longer docs = more inference potential)
                if len(text) > 1500:
                    candidates.append(q)

        print(f"  Found {len(candidates)} candidate queries")

        # Sample ~15 per mode, spread across categories
        import random
        random.seed(42 + hash(mode_key))
        by_cat = {}
        for q in candidates:
            cat = q.get("category", ["unknown"])[0] if isinstance(q.get("category"), list) else q.get("category", "unknown")
            by_cat.setdefault(cat, []).append(q)

        selected = []
        target_per_cat = max(2, 15 // len(by_cat)) if by_cat else 0
        for cat, qs in by_cat.items():
            random.shuffle(qs)
            selected.extend(qs[:target_per_cat])
        selected = selected[:15]  # cap at 15

        print(f"  Selected {len(selected)} for rewriting")
        if not selected:
            continue

        # Batch into groups of 5 (each needs full doc text)
        batches = [selected[i:i+5] for i in range(0, len(selected), 5)]

        mode_queries = []
        for batch_idx, batch in enumerate(batches):
            # Build query+doc pairs text
            pair_texts = []
            for i, q in enumerate(batch):
                doc_id = q["sources"][0]["doc_id"]
                doc = docs_map[doc_id]
                pair_texts.append(
                    f"--- Query {i+1} ---\n"
                    f"Original query: \"{q['query']}\"\n"
                    f"doc_id: {doc_id}\n"
                    f"Document text:\n{doc['text'][:3000]}\n"
                )

            category = _get_category_label([docs_map[q["sources"][0]["doc_id"]] for q in batch])

            prompt = ADVERSARIAL_REWRITE_TEMPLATE.format(
                failure_mode_name=mode_info["name"],
                failure_mode_description=mode_info["description"],
                failure_mode_tag=mode_info["tag"],
                query_doc_pairs="\n".join(pair_texts),
                category=category,
            )

            print(f"  Batch {batch_idx+1}/{len(batches)}: {len(batch)} queries...")
            start = time.time()
            result = chat_completion(
                messages=[
                    {"role": "system", "content": "You are an adversarial evaluation designer for RAG systems. Generate queries that expose retrieval failure modes. Return ONLY a valid JSON array."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=4000,
                temperature=0.5,
                model=GENERATOR_MODEL,
            )
            elapsed = time.time() - start
            print(f"    LLM call: {elapsed:.1f}s")

            try:
                queries = _parse_json_array(result)
                # Backfill titles
                for q in queries:
                    for s in q.get("sources", []):
                        doc = docs_map.get(s["doc_id"])
                        if doc:
                            s["title"] = doc["title"]
                mode_queries.extend(queries)
                print(f"    Got {len(queries)} adversarial rewrites")
            except json.JSONDecodeError as e:
                print(f"    ERROR parsing JSON: {e}")
                raw_path = OUTPUT_DIR / f"adversarial_{mode_key}_batch{batch_idx}_raw.txt"
                raw_path.write_text(result)

        all_adversarial.extend(mode_queries)
        print(f"  Total for {mode_info['name']}: {len(mode_queries)}")

    # Re-number
    for i, q in enumerate(all_adversarial):
        q["id"] = i + 1

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "adversarial_rewrites.json"
    with open(out_path, "w") as f:
        json.dump(all_adversarial, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"ADVERSARIAL REWRITES: {len(all_adversarial)} total")
    print(f"{'='*60}")
    for q in all_adversarial:
        mode = q.get("adversarial_mode", "?")
        sources = ", ".join(s["doc_id"] for s in q.get("sources", []))
        print(f"\n  [{q['id']}] [{mode}] \"{q['query']}\"")
        if q.get("original_query"):
            print(f"       was: \"{q['original_query']}\"")
        print(f"       source: {sources}")
        if q.get("notes"):
            print(f"       why adversarial: {q['notes']}")

    print(f"\n  Saved to {out_path}")
    return all_adversarial


def run_hard_negatives():
    """Strategy 2: Doc-pair adversarial generation.

    Find similar document pairs using embeddings, then generate queries
    that discriminate between them. Tests hard negatives, entity confusion,
    and keyword bait.
    """
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    print(f"\n{'='*60}")
    print(f"Finding similar document pairs via embeddings...")
    print(f"{'='*60}")

    pairs = _find_similar_doc_pairs(docs_map, n_pairs=40)

    # Split pairs into mode buckets
    same_cat_pairs = [p for p in pairs if p["same_category"]]
    cross_cat_pairs = [p for p in pairs if not p["same_category"]]

    print(f"  Found {len(pairs)} similar pairs:")
    print(f"    Same-category (hard negatives): {len(same_cat_pairs)}")
    print(f"    Cross-category (keyword bait): {len(cross_cat_pairs)}")

    # Show top pairs
    print(f"\n  Top 10 most similar pairs:")
    for p in pairs[:10]:
        d_a, d_b = p["doc_a"], p["doc_b"]
        t_a = docs_map[d_a]["title"][:50]
        t_b = docs_map[d_b]["title"][:50]
        print(f"    {p['similarity']:.4f}  {d_a} ({t_a})")
        print(f"              {d_b} ({t_b})")

    all_adversarial = []

    # Assign modes to pairs
    mode_assignments = []

    # Same-category pairs → hard_negative and entity_confusion
    for i, p in enumerate(same_cat_pairs[:20]):
        mode = "entity_confusion" if i % 3 == 0 else "hard_negative"
        mode_assignments.append((p, mode))

    # Cross-category pairs → keyword_bait
    for p in cross_cat_pairs[:10]:
        mode_assignments.append((p, "keyword_bait"))

    print(f"\n  Generating queries for {len(mode_assignments)} pairs...")

    # Group by mode for batching
    by_mode = {}
    for pair, mode in mode_assignments:
        by_mode.setdefault(mode, []).append(pair)

    for mode_key, mode_pairs in by_mode.items():
        mode_info = HARD_NEGATIVE_MODES[mode_key]
        print(f"\n{'='*60}")
        print(f"Mode: {mode_info['name']} ({len(mode_pairs)} pairs)")
        print(f"{'='*60}")

        # Batch into groups of 5 (each needs text from 2 docs)
        batches = [mode_pairs[i:i+5] for i in range(0, len(mode_pairs), 5)]

        mode_queries = []
        for batch_idx, batch in enumerate(batches):
            pair_texts = []
            for i, p in enumerate(batch):
                doc_a = docs_map[p["doc_a"]]
                doc_b = docs_map[p["doc_b"]]
                pair_texts.append(
                    f"--- Pair {i+1} (similarity: {p['similarity']:.4f}) ---\n"
                    f"TARGET doc_a: {p['doc_a']} [{doc_a['category']}]\n"
                    f"Title: {doc_a['title']}\n"
                    f"Text:\n{doc_a['text'][:2500]}\n\n"
                    f"DISTRACTOR doc_b: {p['doc_b']} [{doc_b['category']}]\n"
                    f"Title: {doc_b['title']}\n"
                    f"Text:\n{doc_b['text'][:2500]}\n"
                )

            # Use the majority category
            cats = []
            for p in batch:
                cats.extend(p["categories"])
            from collections import Counter
            category = Counter(cats).most_common(1)[0][0]

            prompt = HARD_NEGATIVE_TEMPLATE.format(
                failure_mode_name=mode_info["name"],
                failure_mode_description=mode_info["description"],
                failure_mode_tag=mode_info["tag"],
                doc_pairs="\n".join(pair_texts),
                category=category,
            )

            print(f"  Batch {batch_idx+1}/{len(batches)}: {len(batch)} pairs...")
            start = time.time()
            result = chat_completion(
                messages=[
                    {"role": "system", "content": "You are an adversarial evaluation designer for RAG systems. Generate queries that expose hard negative confusion between similar documents. Return ONLY a valid JSON array."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=4000,
                temperature=0.5,
                model=GENERATOR_MODEL,
            )
            elapsed = time.time() - start
            print(f"    LLM call: {elapsed:.1f}s")

            try:
                queries = _parse_json_array(result)
                # Backfill titles
                for q in queries:
                    for s in q.get("sources", []):
                        doc = docs_map.get(s["doc_id"])
                        if doc:
                            s["title"] = doc["title"]
                mode_queries.extend(queries)
                print(f"    Got {len(queries)} hard negative queries")
            except json.JSONDecodeError as e:
                print(f"    ERROR parsing JSON: {e}")
                raw_path = OUTPUT_DIR / f"adversarial_hardneg_{mode_key}_batch{batch_idx}_raw.txt"
                raw_path.write_text(result)

        all_adversarial.extend(mode_queries)
        print(f"  Total for {mode_info['name']}: {len(mode_queries)}")

    # Re-number
    for i, q in enumerate(all_adversarial):
        q["id"] = i + 1

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "adversarial_hard_negatives.json"
    with open(out_path, "w") as f:
        json.dump(all_adversarial, f, indent=2, ensure_ascii=False)

    # Save the pairs for reference
    pairs_path = OUTPUT_DIR / "similar_doc_pairs.json"
    with open(pairs_path, "w") as f:
        json.dump(pairs[:40], f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"HARD NEGATIVE QUERIES: {len(all_adversarial)} total")
    print(f"{'='*60}")
    for q in all_adversarial:
        mode = q.get("adversarial_mode", "?")
        sources = ", ".join(s["doc_id"] for s in q.get("sources", []))
        distractor = q.get("distractor_doc", "?")
        print(f"\n  [{q['id']}] [{mode}] \"{q['query']}\"")
        print(f"       target: {sources} | distractor: {distractor}")
        if q.get("notes"):
            print(f"       why adversarial: {q['notes']}")

    print(f"\n  Saved to {out_path}")
    print(f"  Doc pairs saved to {pairs_path}")
    return all_adversarial


def run_adversarial_pass2():
    """Ground golden answers for adversarial queries."""
    docs_map = {d["doc_id"]: d for d in json.load(open("data/documents.json"))}

    for filename in ["adversarial_rewrites.json", "adversarial_hard_negatives.json"]:
        path = OUTPUT_DIR / filename
        if not path.exists():
            print(f"  {filename} not found, skipping")
            continue

        queries = json.load(open(path))
        in_scope = [q for q in queries if q.get("golden_answer") == "DO NOT WRITE YET — will be written in Pass 2"]

        if not in_scope:
            print(f"  {filename}: all already grounded")
            continue

        print(f"\n{'='*60}")
        print(f"{filename}: Grounding {len(in_scope)} golden answers...")
        print(f"{'='*60}")

        def ground_one(query_obj):
            sources = query_obj.get("sources", [])
            doc_ids = [s["doc_id"] for s in sources]
            doc_texts = ""
            for did in doc_ids:
                doc = docs_map.get(did)
                if doc:
                    doc_texts += f"\n--- {did}: {doc['title']} ---\n{doc['text']}\n"

            prompt = PASS2_TEMPLATE.format(
                query=query_obj["query"],
                query_type=query_obj.get("query_type", ""),
                doc_ids=", ".join(doc_ids),
                doc_texts=doc_texts,
            )

            result = chat_completion(
                messages=[
                    {"role": "system", "content": "You write golden answers for RAG evaluation, strictly grounded to provided documents. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=1000,
                temperature=0,
                model=GENERATOR_MODEL,
            )

            text = result.strip()
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group(0)
            try:
                parsed = json.loads(text, strict=False)
                return query_obj["id"], parsed.get("golden_answer", ""), parsed.get("grounding_notes", "")
            except Exception:
                return query_obj["id"], "", f"PARSE ERROR: {text[:200]}"

        completed = 0
        start = time.time()
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(ground_one, q): q for q in in_scope}
            for future in as_completed(futures):
                qid, answer, notes = future.result()
                for q in queries:
                    if q["id"] == qid:
                        q["golden_answer"] = answer
                        q["grounding_notes"] = notes
                        break
                completed += 1
                if completed % 5 == 0 or completed == len(in_scope):
                    print(f"  [{completed}/{len(in_scope)}] {time.time()-start:.1f}s")

        with open(path, "w") as f:
            json.dump(queries, f, indent=2, ensure_ascii=False)

        grounded = sum(1 for q in queries if q.get("golden_answer") and q["golden_answer"] != "DO NOT WRITE YET — will be written in Pass 2")
        print(f"  Grounded {grounded}/{len(in_scope)} answers. Saved to {path}")


# ---------- Main ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate expanded eval set")
    parser.add_argument("--test", action="store_true", help="Phase A: Generate 10-query test sample")
    parser.add_argument("--pass1", action="store_true", help="Run Pass 1 (in-scope query generation, sub-batched)")
    parser.add_argument("--pass1-oos", action="store_true", help="Generate OOS + vague queries (separate from in-scope)")
    parser.add_argument("--pass2", action="store_true", help="Run Pass 2 (golden answer grounding)")
    parser.add_argument("--discover-pairs", action="store_true", help="Discover multi-hop document pairs")
    parser.add_argument("--multihop", action="store_true", help="Generate multi-hop queries from curated + discovered pairs")
    parser.add_argument("--adversarial", action="store_true", help="Generate adversarial queries (rewrites + hard negatives)")
    parser.add_argument("--merge", action="store_true", help="Merge all sets into one file")
    parser.add_argument("--set", type=int, choices=[1,2,3,4,5,6], help="Run only this set number")
    parser.add_argument("--batch", type=int, help="Run only this batch number (1-indexed, use with --pass1 --set N)")
    args = parser.parse_args()

    if not any([args.test, args.pass1, args.pass1_oos, args.pass2, args.merge, args.multihop, args.discover_pairs, args.adversarial]):
        parser.print_help()
        sys.exit(1)

    if args.test:
        run_test()
    elif args.adversarial:
        if args.pass1 or (not args.pass1 and not args.pass2):
            run_adversarial_rewrites()
            run_hard_negatives()
        if args.pass2 or (not args.pass1 and not args.pass2):
            run_adversarial_pass2()
    elif args.discover_pairs:
        discover_multihop_pairs()
    elif args.multihop:
        if args.pass1 or (not args.pass1 and not args.pass2):
            run_multihop_pass1(count=45)
        if args.pass2 or (not args.pass1 and not args.pass2):
            run_multihop_pass2()
    elif args.pass1:
        sets = load_sets()
        if args.set:
            run_pass1(args.set, sets[args.set], batch_num=args.batch)
        else:
            if args.batch:
                print("ERROR: --batch requires --set N")
                sys.exit(1)
            for set_num in sorted(sets.keys()):
                run_pass1(set_num, sets[set_num])
    elif args.pass1_oos:
        sets = load_sets()
        if args.set:
            run_oos_vague(args.set, sets[args.set])
        else:
            for set_num in sorted(sets.keys()):
                run_oos_vague(set_num, sets[set_num])
    elif args.pass2:
        if args.set:
            run_pass2(args.set)
        else:
            sets = load_sets()
            for set_num in sorted(sets.keys()):
                run_pass2(set_num)

    if args.merge:
        merge_sets()
