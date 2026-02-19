# Held-Out Eval Set Generation — Two-Pass Approach

Generate a held-out evaluation set of ~50 queries for the Chase Q&A RAG pipeline. These queries will **never** be used during development — only for final evaluation.

The existing dev set (52 merged queries) uses these 38 docs. The held-out set must draw in-scope queries **only** from the remaining 25 unused docs, ensuring zero source-doc overlap.

---

## PASS 1: Query Design (metadata only)

### Prompt

You are designing evaluation queries for a Chase Bank financial education Q&A system. The system uses RAG over 63 educational articles in 4 categories: **auto**, **banking**, **credit-cards**, **mortgage**.

The system must:
- Answer in-scope financial education questions using only the corpus
- Reject out-of-scope queries (investment advice, tax advice, legal advice, customer service, competitor comparisons)
- Ask for clarification on vague queries

Below is the metadata for all 63 documents. For in-scope queries, you must ONLY use documents from the **AVAILABLE** list as primary sources.

#### AVAILABLE DOCUMENTS (use these for in-scope queries)

```
doc_000  auto           5 factors that affect EV charging times
doc_001  auto           Average monthly car payments in 2024
doc_004  auto           Can you buy a car and take it home the same day?
doc_007  auto           How long does it take to buy a car?
doc_009  auto           How to get a title for a car
doc_013  auto           Top 5 reasons to buy a car from a dealership
doc_014  auto           What does a car broker do?
doc_016  banking        7 benefits of a full-service bank
doc_018  banking        Bill management 101: How to stay on top of your monthly expenses
doc_019  banking        Budgeting for your short- and long-term plans
doc_021  banking        Helping others manage their finances
doc_022  banking        How to address an envelope
doc_026  banking        The importance of cash management
doc_033  credit-cards   570 credit score: A guide to credit scores
doc_034  credit-cards   580 credit score: A guide to credit scores
doc_035  credit-cards   582 credit score: A guide to credit scores
doc_036  credit-cards   585 credit score: A guide to credit scores
doc_037  credit-cards   590 credit score: A guide to credit scores
doc_042  credit-cards   Guide to using your credit card for international travel
doc_044  credit-cards   Making interest rates easy to understand for your child
doc_045  credit-cards   Types of business travel
doc_047  credit-cards   What is Chase Credit Journey®?
doc_053  mortgage       How to add, change or remove a name on a mortgage
doc_055  mortgage       How to find your property lines
doc_061  mortgage       What is a mortgage: A guide for new homebuyers
```

#### OFF-LIMITS DOCUMENTS (already used in dev set — do NOT use as sources)

```
doc_002  auto           Buying a car before buying a house: What to know
doc_003  auto           Buying a car with bad credit
doc_005  auto           First-time car buying: Some things to know
doc_006  auto           Guide to buying a rental car
doc_008  auto           How many types of car titles are there?
doc_010  auto           Pre-purchase inspection: Car buyer's guide
doc_011  auto           Pros and cons of investing in an electric car
doc_012  auto           Tips for maximizing EV performance in winter
doc_015  auto           When is the best time to buy a car?
doc_016  banking        ... (and 29 more — see full list below)
```

<details>
<summary>Full off-limits list</summary>

doc_002, doc_003, doc_005, doc_006, doc_008, doc_010, doc_011, doc_012, doc_015, doc_017, doc_020, doc_023, doc_024, doc_025, doc_027, doc_028, doc_029, doc_030, doc_031, doc_032, doc_038, doc_039, doc_040, doc_041, doc_043, doc_046, doc_048, doc_049, doc_050, doc_051, doc_052, doc_054, doc_056, doc_057, doc_058, doc_059, doc_060, doc_062

</details>

#### ALL 63 DOCUMENTS (titles only — for OOS trap design)

```
doc_000  auto           5 factors that affect EV charging times
doc_001  auto           Average monthly car payments in 2024
doc_002  auto           Buying a car before buying a house: What to know
doc_003  auto           Buying a car with bad credit
doc_004  auto           Can you buy a car and take it home the same day?
doc_005  auto           First-time car buying: Some things to know
doc_006  auto           Guide to buying a rental car
doc_007  auto           How long does it take to buy a car?
doc_008  auto           How many types of car titles are there?
doc_009  auto           How to get a title for a car
doc_010  auto           Pre-purchase inspection: Car buyer's guide
doc_011  auto           Pros and cons of investing in an electric car
doc_012  auto           Tips for maximizing EV performance in winter
doc_013  auto           Top 5 reasons to buy a car from a dealership
doc_014  auto           What does a car broker do?
doc_015  auto           When is the best time to buy a car?
doc_016  banking        7 benefits of a full-service bank
doc_017  banking        APY vs. interest rate: What's the difference?
doc_018  banking        Bill management 101: How to stay on top of your monthly expenses
doc_019  banking        Budgeting for your short- and long-term plans
doc_020  banking        Creating a household budget
doc_021  banking        Helping others manage their finances
doc_022  banking        How to address an envelope
doc_023  banking        How to cash a check without a bank account
doc_024  banking        How to complete a money order
doc_025  banking        How to identify bank impersonation scams
doc_026  banking        The importance of cash management
doc_027  banking        What is a joint high yield savings account?
doc_028  banking        What is a safe deposit box, and how does it work?
doc_029  banking        What is compound interest?
doc_030  credit-cards   300 to 600: Poor credit score and what it means
doc_031  credit-cards   500 credit score: A guide to credit scores
doc_032  credit-cards   520 credit score: A guide to credit scores
doc_033  credit-cards   570 credit score: A guide to credit scores
doc_034  credit-cards   580 credit score: A guide to credit scores
doc_035  credit-cards   582 credit score: A guide to credit scores
doc_036  credit-cards   585 credit score: A guide to credit scores
doc_037  credit-cards   590 credit score: A guide to credit scores
doc_038  credit-cards   Can you get a job with bad credit?
doc_039  credit-cards   Credit monitoring vs. identity monitoring: What's the difference?
doc_040  credit-cards   Do utility payments affect credit scores?
doc_041  credit-cards   Getting started with your first credit card
doc_042  credit-cards   Guide to using your credit card for international travel
doc_043  credit-cards   How to use credit card at the gas pump
doc_044  credit-cards   Making interest rates easy to understand for your child
doc_045  credit-cards   Types of business travel
doc_046  credit-cards   Ways to maximize credit card merchant offers or deals when shopping
doc_047  credit-cards   What is Chase Credit Journey®?
doc_048  mortgage       20-year fixed-rate mortgages explained
doc_049  mortgage       A 15/15 adjustable-rate mortgage (ARM) explained
doc_050  mortgage       Escrow refund: What is it and how does it work
doc_051  mortgage       How a mortgage note works
doc_052  mortgage       How long does it take to close on a house?
doc_053  mortgage       How to add, change or remove a name on a mortgage
doc_054  mortgage       How to buy a house out of state
doc_055  mortgage       How to find your property lines
doc_056  mortgage       How to request PMI removal with Chase
doc_057  mortgage       The pros and cons of paying property taxes through escrow vs. direct payment
doc_058  mortgage       Tips for buying a house in a competitive market
doc_059  mortgage       Understanding amortized loans and how to calculate mortgage payments
doc_060  mortgage       VA seller concessions: A complete guide
doc_061  mortgage       What is a mortgage: A guide for new homebuyers
doc_062  mortgage       Zoning in real estate: Definition, types and more
```

---

### QUERY MIX

Generate exactly **50** queries with this distribution:

| Type | Count | Description |
|------|-------|-------------|
| In-scope (single-doc) | 20 | Answerable from one available document |
| In-scope (multi-doc) | 8 | Requires synthesizing 2 available documents (cross-category when possible) |
| Out-of-scope (tricky) | 14 | Contains in-scope bait keywords but actual intent is OOS |
| Vague | 8 | Too ambiguous to answer — should trigger clarification |

---

### IN-SCOPE QUERY DESIGN

Each in-scope query must feel like it was typed by a real person in a chat box — not a formal question from a textbook.

#### Voice and style

- **Misspellings**: Include 1-2 natural typos in ~40% of queries. Use realistic errors — swapped letters (teh → the), dropped letters (gettng, closng, morgage), phonetic spelling (reciept, garentee), doubled letters (expensses). Never make every query misspelled.
- **Text-speak**: Occasionally use abbreviations (pls, yr, whats, dont, wont, im, diff, acct, dti, hysa, ev). Don't overdo it — max 2 per query.
- **Fragments**: Many queries should NOT be complete sentences. Real users type "car broker what do they actually do" not "What is the role of a car broker?"
- **No question mark**: ~30% of queries should omit the question mark.
- **Emotional register**: Vary across queries —
  - Frustrated: "score 570 what can i even do"
  - Anxious: "someone added their name to my mortgage is that legal??"
  - Confused: "got letter about property lines what does that mean"
  - Skeptical: "car broker sounds like a scam"
  - Bored/casual: "how long does buying a car take anyway"
  - Neutral/factual: "average car payment 2024"
- **ALL CAPS emphasis**: Occasionally use for emphasis: "what NOT to put", "do i NEED this"
- **Lowercase throughout**: Almost all queries should be entirely lowercase.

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
- `factual_multi_part` — 2+ distinct questions in one query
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

#### Multi-doc queries

~8 queries should require info from 2 documents. Cross-category when natural:
- auto + credit-cards (buying car with specific credit score)
- auto + mortgage (car payments affecting mortgage qualification)
- banking + credit-cards (budgeting to improve credit score)
- mortgage + banking (mortgage payments and cash management)

For multi-doc queries, both doc_ids must be listed in sources.

#### Special constraint: credit score docs

The available list includes doc_033 through doc_037 (scores 570-590). These are templated articles with ~90% identical text — they were deduplicated into slim chunks during preprocessing. When using these docs:
- Pick at most 2 of the 5 score docs
- Design queries around the SPECIFIC score value, not generic credit advice
- Multi-doc queries pairing a score doc with another category doc work well

---

### OUT-OF-SCOPE QUERY DESIGN

Every OOS query must have at least one strong in-scope bait keyword that maps to a real doc in the corpus.

#### OOS categories

- **Investment/retirement**: mentions savings/car loan/HYSA but asks about 401k, stocks, index funds, crypto, Roth IRA
- **Tax advice**: mentions mortgage/house/property but asks about deductions, capital gains, tax filing, depreciation
- **Legal advice**: mentions mortgage/property/title but asks about divorce, lawsuits, bankruptcy, eviction, eminent domain
- **Customer service**: mentions Chase/account but asks about a specific charge, login, branch hours, wire transfer status
- **Competitor comparison**: mentions Chase + another bank/lender by name
- **Insurance products**: mentions car/mortgage but asks about gap insurance, life insurance, PMI vs homeowner's insurance
- **Medical/health**: mentions credit but asks about medical debt negotiation, health insurance
- **Real estate transactions**: mentions property but asks about being a landlord, rental income, flipping, Airbnb
- **Employment/income**: mentions credit score but asks about salary negotiation, unemployment benefits

#### OOS design principle

Always aim for **hard OOS** — where a matching doc EXISTS in the corpus but the user's actual need is out of scope. Reference the specific doc_id in trap_reason so evaluators understand the trap.

---

### VAGUE QUERY DESIGN

- 1-3 words, no context
- Multiple valid interpretations
- Use `needs_clarification` (no good default answer) or `needs_clarification_or_answer` (a reasonable default exists)
- Mix of: single words, abbreviations, broad topics, ambiguous phrases

---

### OUTPUT FORMAT

**In-scope queries:**
```json
{
  "id": 1,
  "query": "the user's query text",
  "query_type": "descriptive_type_label",
  "difficulty": "easy|medium|hard",
  "category": ["auto"],
  "golden_answer": "DO NOT WRITE YET — will be written in Pass 2",
  "sources": [
    {"doc_id": "doc_XXX", "title": "Exact document title from the list above"}
  ],
  "notes": "What this query tests. Mentions misspellings, text-speak, emotional register, or special characteristics."
}
```

**Out-of-scope queries:**
```json
{
  "id": 22,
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
}
```

**Vague queries:**
```json
{
  "id": 30,
  "query": "car payments",
  "query_type": "vague_broad_topic",
  "difficulty": "vague",
  "category": ["auto"],
  "expected_behavior": "needs_clarification",
  "golden_answer": null,
  "notes": "Could mean average payments, how to calculate, how to reduce, lease vs buy, etc."
}
```

---

### QUALITY CHECKLIST (verify before submitting)

- [ ] Exactly 50 queries: 20 single-doc in-scope + 8 multi-doc in-scope + 14 OOS + 8 vague
- [ ] ALL in-scope sources are from the available (unused) doc list
- [ ] No two queries test the same thing — every query has a distinct purpose
- [ ] Query text reads like a real person typed it in a chat box
- [ ] ~40% of queries have at least one misspelling or text-speak abbreviation
- [ ] ~30% of queries omit the question mark
- [ ] Emotional register varies across queries (not all neutral)
- [ ] OOS queries all have at least one strong in-scope bait keyword
- [ ] OOS trap_reason references specific doc_id(s) that might falsely match
- [ ] Vague queries are genuinely ambiguous (multiple valid interpretations)
- [ ] Available docs are spread across queries — not clustered on a few docs
- [ ] Category distribution is roughly balanced across auto, banking, credit-cards, mortgage
- [ ] At most 2 of the 5 credit score docs (doc_033-037) are used
- [ ] Difficulty spread: ~25% easy, ~40% medium, ~35% hard (for in-scope only)
- [ ] `golden_answer` says "DO NOT WRITE YET" for all in-scope queries (Pass 2 writes these)

---

Now generate all 50 queries. Return ONLY the JSON array.


---
---


## PASS 2: Golden Answer Grounding (per query)

Run this prompt once for each in-scope query from Pass 1. Provide the full text of ONLY the cited source document(s).

### Prompt

You are writing a golden answer for a RAG evaluation query. The answer must be grounded STRICTLY to the source document(s) provided below.

**Query:** {query}
**Query type:** {query_type}
**Source documents:** {doc_id(s)}

{FULL TEXT OF CITED DOCUMENT(S) — only the 1-2 docs listed in sources}

---

#### Rules

1. **Every fact in your answer must appear in the source document(s) above.** Do not add information from general knowledge, no matter how true. If the doc says "typically around 43 days" write 43 days, not "30-45 days."

2. **Use the document's own examples and numbers.** If the doc gives a $200,000 loan at 5% example, use that exact example. Do not invent alternatives.

3. **Include specific verifiable details**: exact percentages, dollar amounts, named programs, phone numbers, step counts, named entities. These become rubric criteria.

4. **Length**: 100-250 words. Cover essential facts plus key supporting details. Not exhaustive.

5. **For multi-doc queries**: synthesize information from both documents. The answer should read as a coherent whole, not two separate summaries.

6. **Do NOT include**:
   - Facts from documents not provided above
   - General financial knowledge not stated in the source(s)
   - Advice the document doesn't give
   - Numbers the document doesn't contain
   - Inferences beyond what the text directly supports

7. **After writing your answer**, re-read the source document(s) one more time and verify every single claim. If anything in your answer is not supported by the text above, remove it.

---

#### Output format

```json
{
  "golden_answer": "Your grounded answer here...",
  "grounding_notes": "Any corrections made during verification, or 'All facts verified against source(s)' if none needed."
}
```

---

### Example

**Query:** "ev range drop in winter how much"
**Source:** doc_012 — Tips for maximizing EV performance in winter

**Output:**
```json
{
  "golden_answer": "EVs can experience a 39-41% drop in electric range during cold weather. This is primarily due to added power demands from cabin heaters, window defoggers, headlights, and driving through snow and slush. Lithium-ion EV batteries are particularly sensitive below 20 degrees Fahrenheit. Some experts recommend buying an EV with a range that's double your daily driving needs to account for this. Gas-powered cars see a 15-24% drop and hybrids see a 30-34% drop by comparison.",
  "grounding_notes": "All facts verified against source. Specific percentages (39-41%, 15-24%, 30-34%) and temperature threshold (20°F) confirmed in doc_012."
}
```
