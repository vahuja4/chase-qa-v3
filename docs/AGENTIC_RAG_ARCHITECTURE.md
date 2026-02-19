# Agentic RAG Pipeline Architecture

## Overview

This document describes an enhanced RAG pipeline that adds **agentic behavior** when initial retrieval confidence is low. The key insight: we only trigger retries when needed, keeping the common case fast.

---

## Pipeline Flow Diagram

**Legend:**
- 🤖 = LLM call (Ministral 14B unless noted)
- 🐍 = Python only (no LLM)
- 📐 = Embedding model (not LLM)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER QUERY                                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1: PRE-PROCESSING                                                     │
│                                                                             │
│  ┌─────────────────┐    ┌─────────────────┐                                 │
│  │ 🐍 Acronym      │    │ 🤖 Query        │                                 │
│  │ Expansion       │───▶│ Rewriter        │───┐                             │
│  │ (dictionary     │    │ (resolve refs,  │   │                             │
│  │  lookup)        │    │  pronouns)      │   │                             │
│  └─────────────────┘    └─────────────────┘   │                             │
│                                               │                             │
│                              ┌────────────────┴────────────────┐            │
│                              │            PARALLEL             │            │
│                              ▼                                 ▼            │
│                     ┌─────────────────┐              ┌─────────────────┐    │
│                     │ 🤖 Scope Check  │              │ 🤖 Category     │    │
│                     │ (in/out scope)  │              │ Detection       │    │
│                     │                 │              │ (route to index)│    │
│                     └─────────────────┘              └─────────────────┘    │
│                              │                                 │            │
│                              └────────────────┬────────────────┘            │
│                                               ▼                             │
│                                      🐍 Check scope result                  │
│                                      (discard categories if OOS)            │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ Out of scope? → Return refusal + suggestion
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: RETRIEVAL                                                          │
│                                                                             │
│  Categories from Stage 1 (e.g., ["credit-cards", "mortgage"])               │
│                              │                                              │
│              ┌───────────────┼───────────────┐                              │
│              ▼               ▼               ▼     (parallel if multi-cat)  │
│       ┌───────────┐   ┌───────────┐   ┌───────────┐                         │
│       │ 📐 Search │   │ 📐 Search │   │    ...    │                         │
│       │ category 1│   │ category 2│   │           │                         │
│       └───────────┘   └───────────┘   └───────────┘                         │
│              │               │               │                              │
│              └───────────────┼───────────────┘                              │
│                              ▼                                              │
│                     🐍 Merge & Dedupe                                       │
│                              │                                              │
│                              ▼                                              │
│                     ┌─────────────────┐                                     │
│                     │ 🤖 Reranker     │                                     │
│                     │ (score 0-10)    │                                     │
│                     │                 │                                     │
│                     │ Returns top_k:  │                                     │
│                     │  • 1 cat → 6-8  │                                     │
│                     │  • 2+ cat → 10-12│                                    │
│                     └─────────────────┘                                     │
│                              │                                              │
│                              ▼                                              │
│              ┌─────────────────────┐                                        │
│              │ 🐍 CONFIDENCE CHECK │                                        │
│              │ (uses rerank scores)│                                        │
│              │                     │                                        │
│              │ High: top score ≥7  │──────────────────────┐                 │
│              │       AND 3+ chunks │                      │                 │
│              │       score ≥5      │                      │                 │
│              │                     │                      │                 │
│              │ Low: otherwise      │───────┐              │                 │
│              └─────────────────────┘       │              │                 │
│                                            │              │                 │
└────────────────────────────────────────────┼──────────────┼─────────────────┘
                                             │              │
                    ┌────────────────────────┘              │
                    │ Low confidence                        │ High confidence
                    ▼                                       │
┌─────────────────────────────────────────────────┐         │
│  STAGE 3: AGENTIC RETRY (max 1 attempt)         │         │
│                                                 │         │
│  ┌─────────────────────────────────────┐        │         │
│  │ 🤖 LLM Chunk Reader                 │        │         │
│  │ (5 LLM calls - one per chunk)       │        │         │
│  │                                     │        │         │
│  │ For each top-5 chunk:               │        │         │
│  │  • Extract relevant facts           │        │         │
│  │  • Identify what's MISSING          │        │         │
│  │                                     │        │         │
│  │ Output:                             │        │         │
│  │  {                                  │        │         │
│  │    "facts": [...],                  │        │         │
│  │    "missing": "need X info",        │        │         │
│  │    "suggests_query": "..."          │        │         │
│  │  }                                  │        │         │
│  └─────────────────────────────────────┘        │         │
│                    │                            │         │
│                    ▼                            │         │
│  ┌─────────────────────────────────────┐        │         │
│  │ 🤖 Query Reformulator               │        │         │
│  │ (1 LLM call)                        │        │         │
│  │                                     │        │         │
│  │ Uses "missing" info to create       │        │         │
│  │ a more targeted query               │        │         │
│  └─────────────────────────────────────┘        │         │
│                    │                            │         │
│                    ▼                            │         │
│  ┌─────────────────────────────────────┐        │         │
│  │ 📐 Re-retrieve                      │        │         │
│  │ (embedding similarity)              │        │         │
│  │         +                           │        │         │
│  │ 🤖 Re-rank                          │        │         │
│  │ (1 LLM call)                        │        │         │
│  │         +                           │        │         │
│  │ 🐍 Merge Results                    │        │         │
│  │ (combine with original)             │        │         │
│  └─────────────────────────────────────┘        │         │
│                    │                            │         │
└────────────────────┼────────────────────────────┘         │
                     │                                      │
                     └──────────────┬───────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 4: GENERATION                                                         │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🐍 Prepare Generator Input                                      │        │
│  │                                                                 │        │
│  │ • Original query                                                │        │
│  │ • Source chunks (with sentence IDs: D0-S1, D0-S2, ...)         │        │
│  │ • Extracted facts (if agentic path was taken)                  │        │
│  │ • Missing info note (helps generator know limitations)          │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
│                    ▼                                                        │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🤖 Answer Generator                                             │        │
│  │ (1 LLM call - Ministral 14B)                                    │        │
│  │                                                                 │        │
│  │ • Generate answer with inline citations [D0-S1]                 │        │
│  │ • If facts were extracted, use them as hints                    │        │
│  │ • If info is known missing, acknowledge in answer               │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
└────────────────────┼────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 5: VERIFICATION                                                       │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🐍 Citation Verifier                                            │        │
│  │ (Python - dictionary lookup)                                    │        │
│  │                                                                 │        │
│  │ • Check each [D0-S1] citation exists in sentence map            │        │
│  │ • Flag invalid citations                                        │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
│                    ▼                                                        │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🤖 Faithfulness Verifier                                        │        │
│  │ (1 LLM call - Claude Sonnet)                                    │        │
│  │                                                                 │        │
│  │ • For each claim + cited sentence pair:                         │        │
│  │   - Does the claim accurately reflect the source?               │        │
│  │   - Accept paraphrases that preserve meaning                    │        │
│  │   - Reject contradictions or invented numbers                   │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
│                    ▼                                                        │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🐍 Determine Final Status                                       │        │
│  │ (Python - based on verification results)                        │        │
│  │                                                                 │        │
│  │ • Majority unfaithful → insufficient_context                    │        │
│  │ • Some unfaithful → partial                                     │        │
│  │ • All faithful → answered                                       │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
└────────────────────┼────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  🐍 FINAL OUTPUT (Python - assemble response)                                │
│                                                                             │
│  {                                                                          │
│    "status": "answered" | "partial" | "insufficient_context",               │
│    "answer": "...",                                                         │
│    "citations": [...],                                                      │
│    "sources_used": [...],                                                   │
│    "low_confidence_warnings": [...],                                        │
│    "agentic_retry_used": true/false                                         │
│  }                                                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Summary: LLM vs Python Components

| Component | Type | Model | Notes |
|-----------|------|-------|-------|
| Acronym Expansion | 🐍 Python | - | Dictionary lookup |
| Query Rewriter | 🤖 LLM | Ministral 14B | Resolves pronouns/refs |
| Scope Check | 🤖 LLM | Ministral 14B | In/out of scope |
| Category Detection | 🤖 LLM | Ministral 14B | Routes to index |
| Vector Search | 📐 Embedding | all-MiniLM-L6-v2 | Similarity search |
| Reranker | 🤖 LLM | Ministral 14B | Scores 0-10 |
| Confidence Check | 🐍 Python | - | Analyzes rerank scores |
| LLM Chunk Reader | 🤖 LLM | Ministral 14B | 5 calls (1 per chunk) |
| Query Reformulator | 🤖 LLM | Ministral 14B | Creates retry query |
| Merge Results | 🐍 Python | - | Combines chunk lists |
| Prepare Generator Input | 🐍 Python | - | Formats prompt |
| Answer Generator | 🤖 LLM | Ministral 14B | Generates answer |
| Citation Verifier | 🐍 Python | - | Dictionary lookup |
| Faithfulness Verifier | 🤖 LLM | Claude Sonnet | Checks claims |
| Determine Status | 🐍 Python | - | Business logic |
| Assemble Output | 🐍 Python | - | Format response |

---

## Design Decisions

### 1. Scope Check + Category Detection: Parallel with Waste

Scope check and category detection run **in parallel** to minimize latency. If the query turns out to be out-of-scope, we discard the category result (wasted call, but rare).

```
Query → ┬→ 🤖 Scope Check      ──┐
        │                        │
        └→ 🤖 Category Detection ─┴→ 🐍 Check scope result
                                         │
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
                    OOS: return early              In scope: continue
                    (discard categories)           (use categories for retrieval)
```

### 2. Multi-Category Queries: Parallel Retrieval

When category detection returns multiple categories, we search indexes **in parallel**, then merge before reranking:

```
Category Detection → ["credit-cards", "mortgage"]
         │
         ├──────────────────┬──────────────────┐
         ▼                  ▼                  │
   📐 Search            📐 Search             │  (parallel)
   credit-cards         mortgage              │
   index                index                 │
         │                  │                  │
         └────────┬─────────┘                  │
                  ▼                            │
         🐍 Merge & Dedupe ◄───────────────────┘
                  │
                  ▼
         🤖 Reranker (single call on merged set)
```

### 3. Dynamic Chunk Count (top_k)

The number of chunks passed to the generator depends on category spread:

| Query Type | Categories | top_k | Rationale |
|------------|------------|-------|-----------|
| Single-category | 1 | 6-8 | Focused, one topic |
| Multi-category | 2+ | 10-12 | Need coverage across topics |

```python
def get_top_k(categories: list) -> int:
    """Determine chunk count based on category spread."""
    if len(categories) == 1:
        return 7  # single category: 6-8 range
    else:
        return 11  # multi-category: 10-12 range
```

For **agentic retry path**: after merging original + new chunks, apply the same cap before passing to generator.

---

## Key Components

### 1. Confidence Check (Trigger for Agentic Path)

The confidence check uses reranker scores - **no extra LLM call needed**.

```python
def check_retrieval_confidence(reranked_results: list) -> dict:
    """
    Determine if retrieval quality is sufficient.

    Returns:
        {
            "confident": bool,
            "reason": str,
            "top_score": float,
            "num_relevant": int
        }
    """
    if not reranked_results:
        return {"confident": False, "reason": "no_results", "top_score": 0, "num_relevant": 0}

    scores = [r.get("rerank_score", 0) for r in reranked_results]
    top_score = max(scores)
    num_relevant = sum(1 for s in scores if s >= 5)

    # High confidence: top score >= 7 AND at least 3 chunks score >= 5
    confident = top_score >= 7 and num_relevant >= 3

    if not confident:
        if top_score < 5:
            reason = "top_result_weak"
        elif num_relevant < 3:
            reason = "few_relevant_chunks"
        else:
            reason = "borderline_confidence"
    else:
        reason = "sufficient"

    return {
        "confident": confident,
        "reason": reason,
        "top_score": top_score,
        "num_relevant": num_relevant
    }
```

### 2. LLM Chunk Reader

Reads chunks and extracts structured facts + identifies gaps.

```python
CHUNK_READER_PROMPT = """You are a fact extractor. Given a user query and a document chunk, extract:
1. FACTS: Specific facts from this chunk that help answer the query
2. MISSING: What information would be needed to fully answer the query but is NOT in this chunk

Be precise. Only extract facts that are actually stated, not implied.

OUTPUT FORMAT (JSON only):
{
    "facts": [
        {"fact": "the specific fact", "sentence": "exact quote from chunk"}
    ],
    "missing": "description of what info is missing",
    "relevance": "high" | "medium" | "low",
    "suggests_query": "a better query to find missing info" or null
}
"""

def read_chunk_with_llm(query: str, chunk: dict) -> dict:
    """Extract facts and identify gaps in a single chunk."""
    user_prompt = f"""Query: {query}

Document Title: {chunk['title']}
Document Content: {chunk['text']}

Extract facts and identify what's missing."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": CHUNK_READER_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=300,
        temperature=0
    )

    return parse_chunk_reader_response(result)
```

### 3. Query Reformulator

Uses the "missing" information to create a targeted retry query.

```python
REFORMULATOR_PROMPT = """You are a search query optimizer. Given:
1. The original user query
2. What we found (extracted facts)
3. What's missing

Create a NEW search query that would help find the missing information.

Rules:
- Keep it concise (under 15 words)
- Focus on the MISSING information
- Use different keywords than the original query

OUTPUT: Just the new query, nothing else.
"""

def reformulate_query(original_query: str, extracted_facts: list, missing_info: str) -> str:
    """Generate a reformulated query targeting missing information."""
    facts_summary = "\n".join(f"- {f['fact']}" for f in extracted_facts[:5])

    user_prompt = f"""Original query: {original_query}

What we found:
{facts_summary}

What's missing: {missing_info}

Generate a search query to find the missing information."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": REFORMULATOR_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=50,
        temperature=0.3  # Slight creativity for query variation
    )

    return result.strip()
```

### 4. Enriched Generator Input

When agentic path is taken, generator receives additional context.

```python
ENRICHED_GENERATOR_PROMPT = """You are an educational assistant for Chase Bank financial topics.

You are given:
1. Source documents with sentence IDs [D0-S1], [D0-S2], etc.
2. Pre-extracted facts from these documents (use as hints, but cite original sentences)
3. Known gaps in the available information

RULES:
- Cite sentence IDs for every claim
- If pre-extracted facts highlight something, verify in source and cite
- Acknowledge known gaps honestly ("The documents don't cover X...")
- Prefer answering with what IS available over refusing

{standard_grounding_rules}
"""
```

---

## Decision Points

| Condition | Action |
|-----------|--------|
| Out of scope | Return refusal with suggestion |
| High confidence (top≥7, 3+ relevant) | Skip agentic path, go directly to generator |
| Low confidence, retry not used | Trigger LLM chunk reading + query reformulation |
| Low confidence, retry already used | Proceed to generator with enriched context |
| Majority citations unfaithful | Return insufficient_context |

---

## Cost/Latency Analysis

### Fast Path (High Confidence) - ~80% of queries

| Step | LLM Calls | Parallelism |
|------|-----------|-------------|
| Query Rewriter | 1 | - |
| Scope Check + Category Detection | 2 | **parallel** (counts as 1 latency-wise) |
| Reranking | 1 | - |
| Generation | 1 | - |
| Faithfulness | 1 (Sonnet) | - |
| **Total** | **6 calls** | **5 sequential steps** |

### Agentic Path (Low Confidence) - ~20% of queries

| Step | LLM Calls | Parallelism |
|------|-----------|-------------|
| Fast path (through reranking) | 4 | as above |
| Chunk reading | 5 | **parallel** (1 per chunk, counts as 1 step) |
| Query reformulation | 1 | - |
| Re-ranking (retry) | 1 | - |
| Generation | 1 | - |
| Faithfulness | 1 (Sonnet) | - |
| **Total** | **13 calls** | **8 sequential steps** |

### Why this is acceptable:
1. Only triggered when initial retrieval confidence is low
2. Prevents "insufficient_context" responses that frustrate users
3. Better answer quality on hard queries
4. Parallel calls (scope+category, chunk reading) minimize latency impact

---

## Implementation Order

1. **Phase 1: Confidence Check** (low effort)
   - Add `check_retrieval_confidence()` to `llm_utils.py`
   - Log confidence stats to understand baseline

2. **Phase 2: LLM Chunk Reader** (medium effort)
   - Create `src/chunk_reader.py`
   - Test fact extraction quality

3. **Phase 3: Query Reformulator** (medium effort)
   - Create `src/query_reformulator.py`
   - Test on known low-confidence queries

4. **Phase 4: Integration** (medium effort)
   - Modify `rag_pipeline.py` to conditionally use agentic path
   - Add `agentic_retry_used` to response

5. **Phase 5: Evaluation** (ongoing)
   - Run evals comparing with/without agentic path
   - Tune confidence thresholds

---

## Example: Agentic Path in Action

**Query:** "What's the difference between APR and APY?"

**Step 1: Initial Retrieval**
- Top chunks mostly about APY (savings accounts)
- Reranker scores: [8, 7, 4, 3, 2]
- Confidence check: top_score=8, num_relevant=2 → **LOW** (need 3+)

**Step 2: LLM Chunk Reading**
```json
{
  "facts": [
    {"fact": "APY includes compound interest", "sentence": "APY incorporates..."},
    {"fact": "APY is used for savings accounts", "sentence": "When comparing..."}
  ],
  "missing": "No information about APR found in these chunks",
  "suggests_query": "APR annual percentage rate credit cards"
}
```

**Step 3: Query Reformulation**
- New query: "What is APR annual percentage rate on credit cards loans"

**Step 4: Re-retrieve + Merge**
- New chunks about APR from credit-cards category
- Merged with original APY chunks
- Now have both APR and APY content

**Step 5: Enriched Generation**
- Generator sees facts about both APR and APY
- Produces complete comparison answer
- Status: "answered" instead of "partial"

---

## Files to Create/Modify

| File | Action | Description |
|------|--------|-------------|
| `src/confidence.py` | Create | Confidence check logic |
| `src/chunk_reader.py` | Create | LLM chunk reading |
| `src/query_reformulator.py` | Create | Query reformulation |
| `src/rag_pipeline.py` | Modify | Add agentic path branching |
| `src/generator.py` | Modify | Accept enriched input |
| `eval/eval_cases.json` | Modify | Add low-confidence test cases |
