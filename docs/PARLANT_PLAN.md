# Plan: Parlant-Based Personalized Chase Q&A System

## Context

The current Chase Q&A system (V2/V3) treats every user identically — a customer with $200K in savings and a first-time credit builder both get the same mortgage answer. Parlant's architecture solves this by dynamically assembling only the relevant behavioral context per conversation turn: **guidelines** match conversation moments, **customer variables** drive personalization, and a **deferred retriever** filters documents based on which guidelines matched. Instead of one monolithic RAG pipeline, we get a system where the right docs are returned *because* the right personalization guidelines matched *because* the customer context warranted it.

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                      Parlant Engine                           │
│                                                               │
│  Customer Message                                             │
│       │                                                       │
│       ├──────────────────────────┐                            │
│       ▼                          ▼                            │
│  ┌──────────────┐    ┌─────────────────────┐                 │
│  │  Guideline   │    │  Deferred Retriever  │  ◄── PARALLEL  │
│  │  Matcher     │    │  (V3 hybrid search   │                │
│  │              │    │   + reranking)        │                │
│  │  14 guidelines    │                      │                │
│  │  + customer vars  │  Runs full pipeline:  │                │
│  └──────┬───────┘    │  decompose → embed    │                │
│         │            │  + BM25 → rerank      │                │
│         │            └──────────┬────────────┘                │
│         │                       │                             │
│         ▼                       ▼                             │
│  ┌─────────────────────────────────────────┐                 │
│  │  Deferred Callback                       │                │
│  │                                          │                │
│  │  Personalization guideline matched?      │                │
│  │  YES → filter docs to curated set        │                │
│  │  NO  → pass through reranked top-k       │                │
│  └──────────────┬──────────────────────────┘                 │
│                 │                                             │
│                 ▼  filtered docs + matched guideline actions  │
│  ┌──────────────┐                                            │
│  │  Response     │                                           │
│  │  Generation   │                                           │
│  └──────────────┘                                            │
└──────────────────────────────────────────────────────────────┘
```

**Key difference from V2/V3**: Retrieval runs in parallel with guideline matching (zero latency cost). Personalization guidelines filter the retrieved docs down to a curated set — the generator only sees what's relevant for *this customer asking this question*.

**Key difference from v1 of this plan**: No scoped retrievers, no topic guidelines. One agent-level deferred retriever handles all retrieval. The agent description provides behavioral tone. Personalization guidelines own the doc-set curation.

## File Structure

```
src/parlant_agent/
├── setup_agent.py              # Main: creates agent, wires everything
├── guidelines/
│   ├── personalization.py      # Customer-context guidelines + doc-set mappings
│   ├── safety.py               # Scope, OOS, compliance guidelines
│   └── relationships.py        # Priority
├── retriever.py                # Single deferred retriever (V3 hybrid + rerank)
├── variables.py                # Customer variable definitions
├── glossary.py                 # Chase + financial domain terms
├── customers.py                # Sample customer profiles for demo
└── demo.py                     # Interactive demo with multiple personas
```

## Step 1: Install & Configure Parlant

**Files**: `requirements.txt`, `.env`

- `pip install parlant` (includes SDK + server)
- Configure LLM backend — Parlant supports multiple providers. We'll use Claude (Anthropic API)
- Parlant server runs on port 8800, uses local JSON storage (no MongoDB for dev)

## Step 2: Define Customer Variables

**File**: `src/parlant_agent/variables.py`

Five context variables that drive personalization:

| Variable | Type | Example Values | Purpose |
|----------|------|---------------|---------|
| `account_balance` | number | 2000, 200000 | Tier advice (starter vs premium) |
| `credit_score` | number | 520, 740 | Credit-appropriate guidance |
| `annual_income` | number | 45000, 180000 | Affordability context |
| `existing_products` | list | ["checking", "credit_card"] | Cross-sell, product-aware answers |
| `life_stage` | string | "student", "first_time_buyer", "retiree" | Life-stage-appropriate framing |

## Step 3: Define Customer Tags & Sample Profiles

**File**: `src/parlant_agent/customers.py`

Tags: `high_net_worth`, `credit_builder`, `first_time_buyer`, `existing_homeowner`, `auto_shopper`

| Name | Balance | Score | Products | Life Stage |
|------|---------|-------|----------|------------|
| Sarah (wealthy) | $250K | 780 | checking, savings, credit_card | homeowner |
| Marcus (starter) | $2K | 520 | checking | student |
| Elena (first-time) | $35K | 690 | checking, savings | first_time_buyer |
| James (retiree) | $150K | 750 | checking, savings, mortgage | retiree |

## Step 4: Deferred Retriever

**File**: `src/parlant_agent/retriever.py`

Single agent-level deferred retriever. Reuses the V3 pipeline: query decomposition → EmbeddingGemma + BM25 hybrid search → Haiku LLM listwise reranking with relevance floor cutoff.

### How It Works

```python
async def chase_retriever(ctx: p.RetrieverContext) -> p.DeferredRetriever:
    """Runs in parallel with guideline matching — zero latency cost."""
    if last_message := ctx.interaction.last_customer_message:
        query = last_message.content

        # Full V3 retrieval pipeline
        sub_queries = decompose_query(query)
        candidates, debug = retrieve_multi(sub_queries, documents, top_k=10)
        reranked, details = rerank_llm(query, candidates, top_k=6)
        all_results = [doc for doc, _ in reranked]
    else:
        all_results = []

    async def deferred(engine_ctx: p.EngineContext) -> p.RetrieverResult | None:
        """Runs after matching — filters based on personalization guidelines."""
        if not all_results:
            return None

        matched_ids = {g.id for g in engine_ctx.state.guidelines}

        # Check if any personalization guideline matched
        for gid in matched_ids:
            if gid in PERSONALIZATION_DOC_MAP:
                target_doc_ids = PERSONALIZATION_DOC_MAP[gid]
                # Intersection: keep only reranked docs in the curated set
                filtered = [d for d in all_results if d["doc_id"] in target_doc_ids]
                if filtered:
                    return p.RetrieverResult(filtered)
                # Curated set didn't overlap with search results — fall through

        # No personalization matched (or no overlap) — return reranked top-k
        return p.RetrieverResult(all_results)

    return deferred

# Attach at agent level — runs on every turn
await agent.attach_retriever(chase_retriever)
```

### Personalization Doc-Set Map

Maps personalization guideline IDs → curated doc sets. Each personalization guideline maps to the specific documents most relevant for that customer context.

```python
PERSONALIZATION_DOC_MAP = {
    "P1":  {"doc_061", "doc_056"},                              # high-balance mortgage
    "P2":  {"doc_061", "doc_056", "doc_019", "doc_020"},        # low-balance mortgage
    "P3":  {"doc_030", "doc_031", "doc_032", "doc_033",         # low credit score
            "doc_034", "doc_035", "doc_036", "doc_037", "doc_047"},
    "P4":  {"doc_061", "doc_001"},                              # high credit score
    "P5":  {"doc_003", "doc_030"},                              # bad credit car buying
    "P6":  {"doc_061", "doc_050", "doc_052", "doc_056"},        # first-time buyer
    "P7":  {"doc_030", "doc_041", "doc_019", "doc_020"},        # student
    "P8":  {"doc_048", "doc_059"},                              # retiree mortgage
    "P9":  {"doc_017", "doc_029", "doc_027"},                   # savings cross-sell
    "P10": {"doc_041", "doc_030"},                              # credit card cross-sell
    "P11": {"doc_002"},                                         # auto→house DTI
}
```

### Multiple Personalization Guidelines

When multiple personalization guidelines match (e.g., P2 low-balance + P6 first-time buyer for Elena asking about mortgages), the deferred callback takes the **union** of their doc sets:

```python
matched_doc_sets = [PERSONALIZATION_DOC_MAP[gid] for gid in matched_ids
                    if gid in PERSONALIZATION_DOC_MAP]
if matched_doc_sets:
    target_doc_ids = set.union(*matched_doc_sets)
    filtered = [d for d in all_results if d["doc_id"] in target_doc_ids]
```

This ensures Elena gets doc_061 (mortgage basics) + doc_056 (PMI) + doc_050 (escrow) + doc_052 (closing costs) + doc_019/020 (budgeting) — the union of P2 and P6.

## Step 5: Personalization Guidelines

**File**: `src/parlant_agent/guidelines/personalization.py`

Personalization guidelines are **actionable** (condition + action). They drive two things:
1. **Behavioral framing** — the action tells the agent how to tailor the response
2. **Doc-set filtering** — their ID maps to a curated doc set in `PERSONALIZATION_DOC_MAP` (Step 4)

Every personalization guideline references ONLY concepts that exist in the docs.

### Balance-Aware (mortgage context)

| # | Condition | Action | Doc Filter |
|---|-----------|--------|------------|
| P1 | Customer asks about mortgages AND account_balance > $100,000 | Emphasize conventional loans with strong down payments (20%+ to avoid PMI), mention that higher-value properties may require jumbo loans, and highlight how larger down payments reduce total interest | doc_061, doc_056 |
| P2 | Customer asks about mortgages AND account_balance < $20,000 | Focus on FHA loans (3.5% min down), explain PMI and when it can be removed, and emphasize saving strategies | doc_061, doc_056, doc_019, doc_020 |

### Credit-Score-Aware

| # | Condition | Action | Doc Filter |
|---|-----------|--------|------------|
| P3 | Customer asks about loans/credit AND credit_score < 620 | Prioritize credit-building strategies: payment history is the biggest factor, keep utilization low. Mention Chase Credit Journey for free monitoring. Be encouraging but realistic. | doc_030, doc_031-037, doc_047 |
| P4 | Customer asks about loans/credit AND credit_score > 720 | Explain how their strong score qualifies them for better loan terms and lower interest rates. Encourage rate-shopping. | doc_061, doc_001 |
| P5 | Customer asks about buying a car AND credit_score < 620 | Focus on the bad-credit car buying guide: research lenders who serve lower-credit borrowers, save for a larger down payment, consider a co-signer, and work on improving score first | doc_003, doc_030 |

### Life-Stage

| # | Condition | Action | Doc Filter |
|---|-----------|--------|------------|
| P6 | life_stage is 'first_time_buyer' AND customer asks about buying a home | Walk through the homebuying process step-by-step. Explain escrow, PMI, closing timeline, and mortgage basics without assuming prior knowledge. | doc_061, doc_050, doc_052, doc_056 |
| P7 | life_stage is 'student' AND customer asks about building credit or budgeting | Keep explanations beginner-friendly. Prioritize credit-building fundamentals, first credit card guidance, and budgeting. | doc_030, doc_041, doc_019, doc_020 |
| P8 | life_stage is 'retiree' AND customer asks about mortgage | Focus on refinancing considerations, fixed-rate stability, and payment calculation transparency | doc_048, doc_059 |

### Product-Aware Cross-Sell

| # | Condition | Action | Doc Filter |
|---|-----------|--------|------------|
| P9 | Customer has checking but no savings AND conversation touches saving money or interest | Mention benefits of high-yield savings, explain APY and compound interest | doc_017, doc_029, doc_027 |
| P10 | Customer has no credit card AND asks about building credit | Recommend exploring a first credit card as a credit-building tool. Explain responsible usage. | doc_041, doc_030 |
| P11 | Customer has auto loan AND asks about buying a house | Proactively address how the existing auto loan affects mortgage eligibility (DTI impact, credit implications) | doc_002 |

**Total personalization guidelines: 11** (all grounded, all topic-scoped, all with doc-set mappings)

### Removed:
- ~~P12 (improve_credit goal)~~ — goal-based agenda, not personalization. Fires on every message, doc filter misaligns with topic.
- ~~P13 (buy_house goal)~~ — same issue. Cross-cutting goal steering, not personalizing the answer.
- ~~"Authorized user status"~~ — zero mentions in corpus
- ~~"Negotiating position with good credit"~~ — not covered
- ~~"Down payment assistance programs"~~ — single passing mention in doc_054
- ~~"Investment property considerations"~~ — only a brief mention in doc_054
- ~~"First-time buyer programs"~~ — no specific program coverage

## Step 6: Safety & Scope Guidelines

**File**: `src/parlant_agent/guidelines/safety.py`

All safety guidelines are **actionable** with `criticality=HIGH`.

| # | Condition | Action | Criticality |
|---|-----------|--------|-------------|
| S1 | Customer asks about topics unrelated to banking, credit, mortgages, or auto | Politely redirect to Chase customer service | HIGH |
| S2 | Customer asks for specific investment advice or what to do with their money | Clarify we provide education, not personalized financial advice | HIGH |

**Total safety guidelines: 2**

### Vague Query (Observational)

| # | Condition | Type |
|---|-----------|------|
| O1 | Customer's question is too vague to determine what they need help with | Observation → ask clarifying question |

**Total guidelines: 11 personalization + 2 safety + 1 observation = 14**

## Step 7: Guideline Relationships

**File**: `src/parlant_agent/guidelines/relationships.py`

### Priority (safety always wins)
- S1 (OOS) prioritizes over all personalization guidelines
- S2 (personal advice) prioritizes over all personalization guidelines

## Step 8: Financial Domain Glossary

**File**: `src/parlant_agent/glossary.py`

~20 terms, all verified to appear in the corpus:

| Term | Grounded In |
|------|-------------|
| APR (Annual Percentage Rate) | doc_001, doc_003, doc_061 |
| APY (Annual Percentage Yield) | doc_017, doc_029 |
| PMI (Private Mortgage Insurance) | doc_056, doc_061 |
| DTI (Debt-to-Income ratio, 43% max) | doc_002, doc_061 |
| LTV (Loan-to-Value ratio) | doc_056 |
| FHA Loan (3.5% min down) | doc_061 |
| ARM (Adjustable-Rate Mortgage) | doc_049 |
| Chase Credit Journey | doc_047 |
| Amortization | doc_059 |
| Escrow | doc_050, doc_057 |
| Credit utilization ratio | doc_030 |
| Co-signer | doc_003, doc_053 |
| Down payment | doc_001, doc_003, doc_061 |
| Closing costs | doc_052 |
| Refinancing | doc_048 |
| SOC (State of Charge, for EVs) | doc_000 |
| DC Fast Charging | doc_000 |
| Hard inquiry | doc_002 |
| Compound interest | doc_029 |
| Money order | doc_024 |

## Step 9: Agent Setup Script

**File**: `src/parlant_agent/setup_agent.py`

Orchestration script that:
1. Connects to Parlant server
2. Creates "Chase Financial Advisor" agent with behavioral description (see below)
3. Registers glossary terms
4. Creates customer variables
5. Creates 11 personalization + 2 safety + 1 observational = **14 total** guidelines
6. Attaches single deferred retriever at agent level
7. Sets up guideline relationships (priority)
8. Creates sample customers with variable values and tags

Idempotent — running again updates existing entities.

### Agent Description (Behavioral Tone)

Instead of 28 topic guidelines, the agent description provides the behavioral framing that applies to every response:

> You are a Chase financial education assistant. You help customers understand banking, credit, mortgages, and auto financing using Chase's educational content.
>
> **Tone**: Be thorough but approachable. Don't assume prior knowledge — explain concepts from the ground up. Use concrete examples and numbers where possible (e.g., "on a $300K mortgage at 7%, that's roughly $2,000/month").
>
> **Structure**: When answering, provide actionable information. If there are clear steps, list them. If there are trade-offs, lay them out. If something depends on the customer's situation, say so.
>
> **Boundaries**: You provide education, not personal financial advice. You can explain how things work and what factors to consider, but you don't tell customers what to do with their money.
>
> **Coverage**: banking (savings, checking, budgeting, fraud prevention), credit (scores, cards, building credit), mortgage (buying, refinancing, loan types, PMI, escrow), and auto (car buying, financing, EVs).

## Step 10: Demo Script

**File**: `src/parlant_agent/demo.py`

Interactive demo showing personalization. Same question, different answers:

```
Query: "What do I need to know about getting a mortgage?"

→ Sarah (balance: $250K, score: 780):
  Guidelines matched: P1 (high balance) + P4 (good credit)
  Retriever: searched all docs, deferred filtered to P1∪P4 = {doc_061, doc_056, doc_001}
  Response focuses on: conventional loans, 20%+ down to avoid PMI,
  740+ qualifying for best rates, rate-shopping

→ Marcus (balance: $2K, score: 520):
  Guidelines matched: P2 (low balance) + P3 (poor credit)
  Retriever: searched all docs, deferred filtered to P2∪P3 = {doc_061, doc_056,
  doc_019, doc_020, doc_030, doc_031-037, doc_047}
  Response focuses on: FHA loans with 3.5% down, PMI explained,
  credit building as prerequisite, Chase Credit Journey, budgeting

→ Elena (balance: $35K, score: 690):
  Guidelines matched: P6 (first-time buyer)
  Retriever: searched all docs, deferred filtered to P6 = {doc_061, doc_050, doc_052, doc_056}
  Response focuses on: step-by-step homebuying process, escrow explained,
  closing costs, PMI — all without assuming prior knowledge
```

## Step 11: Web UI Integration

**Files**: `app.py` (modify), `templates/index.html` (modify)

Add a "Parlant" tab alongside V2/V3. The UI will:
- Customer selector dropdown (Sarah, Marcus, Elena, James)
- Customer variables sidebar panel
- Chat interface via Parlant client SDK
- Debug panel showing which guidelines matched + which docs were filtered

## Verification

1. **Install**: `pip install parlant` succeeds, server starts on port 8800
2. **Setup**: `setup_agent.py` creates all 14 guidelines + 4 customers without errors
3. **Retriever**: Hybrid search + reranking runs and returns results for test queries
4. **Personalization**: Same mortgage question → different doc sets for Sarah vs Marcus vs Elena
5. **No personalization**: Generic question without customer context → full reranked results pass through
6. **Scope**: Off-topic questions get polite redirects (S1)
7. **Vague query**: "What are my options?" triggers O1 → clarifying question
8. **Guideline trace**: Verify correct guidelines matched via Parlant's built-in debug

## Key Files to Modify

| File | Action |
|------|--------|
| `requirements.txt` | Add `parlant` |
| `.env` | Add Parlant LLM config |
| `app.py` | Add Parlant tab route |
| `templates/index.html` | Add Parlant UI tab |

## Key Files to Create

| File | Purpose |
|------|---------|
| `src/parlant_agent/setup_agent.py` | Main setup (14 guidelines, 4 customers, glossary, agent description) |
| `src/parlant_agent/guidelines/personalization.py` | 11 personalization guidelines with doc-set mappings |
| `src/parlant_agent/guidelines/safety.py` | 2 safety guidelines (criticality=HIGH) + 1 observation |
| `src/parlant_agent/guidelines/relationships.py` | Priority relationships |
| `src/parlant_agent/retriever.py` | Single deferred retriever (V3 decompose + hybrid search + rerank) |
| `src/parlant_agent/variables.py` | 5 customer variables |
| `src/parlant_agent/glossary.py` | ~20 verified financial terms |
| `src/parlant_agent/customers.py` | 4 sample profiles + 5 tags |
| `src/parlant_agent/demo.py` | Interactive personalization demo |

## Design Decisions Log

### v1 → v2 changes
1. **Scoped retrievers → single deferred retriever**: Eliminated 29 per-guideline retrievers. One agent-level deferred retriever runs V3 hybrid search + reranking in parallel with guideline matching. Zero latency cost.
2. **Personalization guidelines own doc filtering**: Doc-set curation lives in personalization guidelines. The deferred callback checks which personalization guidelines matched and filters accordingly. Multiple matches → union of doc sets.

### v2 → v3 changes (this revision)
3. **Removed all 28 topic guidelines**: Topic guidelines added matcher cost (28 conditions evaluated every turn) without proportional value. Their actions were generic ("answer using the retrieved documents") — the LLM already does this given good docs. Behavioral tone moved to the agent description.
4. **Agent description replaces topic guidelines**: A well-crafted agent description provides the same behavioral framing (be thorough, don't assume knowledge, use examples, explain trade-offs) without per-turn matching overhead.
5. **Guideline count: 44 → 14**: 11 personalization + 2 safety + 1 observation. Fewer guidelines = faster matching, simpler debugging, lower cost.
6. **No disambiguation needed**: Without topic guidelines, O1 simply asks a clarifying question when the query is too vague. No need to disambiguate "between" specific guidelines.
7. **Removed goal-based guidelines (P12, P13)**: Goal-based guidelines that fire on every message aren't personalization — they're agenda-pushing. All personalization guidelines must be topic-scoped so doc filters align with what the customer is asking about.
8. **All personalization guidelines are topic-scoped**: Every guideline condition includes both a customer attribute (balance, score, life_stage, products) AND a topic qualifier. This ensures the doc filter always makes sense for the question being asked.
