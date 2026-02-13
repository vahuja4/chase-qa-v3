# No-Embedding Pipeline Architecture

## Overview

An alternative RAG pipeline that **does not use embeddings or vector search**. Instead, it relies on:
1. Category detection to narrow scope
2. Small LM filtering (high recall) to reject obviously irrelevant chunks
3. Full LLM reading on the filtered set

**Use cases:**
- Baseline comparison against embedding-based pipeline
- Environments where embedding models aren't available
- Simpler deployment (no vector DB, no embedding model)

---

## Corpus Stats

| Category | Chunks |
|----------|--------|
| auto | 77 |
| banking | 82 |
| credit-cards | 88 |
| mortgage | 93 |
| **Total** | **340** |

---

## Pipeline Flow Diagram

**Legend:**
- 🤖 = LLM call
- 🐍 = Python only (no LLM)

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
│  │                 │    │ (Ministral 14B) │   │                             │
│  └─────────────────┘    └─────────────────┘   │                             │
│                                               │                             │
│                              ┌────────────────┴────────────────┐            │
│                              │            PARALLEL             │            │
│                              ▼                                 ▼            │
│                     ┌─────────────────┐              ┌─────────────────┐    │
│                     │ 🤖 Scope Check  │              │ 🤖 Category     │    │
│                     │ (Ministral 14B) │              │ Detection       │    │
│                     │                 │              │ (Ministral 14B) │    │
│                     └─────────────────┘              └─────────────────┘    │
│                              │                                 │            │
│                              └────────────────┬────────────────┘            │
│                                               ▼                             │
│                                      🐍 Check scope result                  │
│                                      (discard categories if OOS)            │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ Out of scope? → Return refusal
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: LOAD CHUNKS BY CATEGORY                                            │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🐍 Load ALL chunks from detected category(ies)                  │        │
│  │                                                                 │        │
│  │ Single category:  ~85 chunks                                    │        │
│  │ Multi-category:   ~170 chunks                                   │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 3: SMALL LM FILTERING (High Recall)                                   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🤖 Ministral 8B - Batch Filter                                  │        │
│  │                                                                 │        │
│  │ • Process chunks in batches of 4                                │        │
│  │ • Binary decision: "possibly relevant" vs "definitely not"      │        │
│  │ • HIGH RECALL: only reject obvious misses                       │        │
│  │ • Run batches in PARALLEL for speed                             │        │
│  │                                                                 │        │
│  │ Single category:  ~85 chunks → ~22 batches → ~15-25 kept        │        │
│  │ Multi-category:   ~170 chunks → ~43 batches → ~25-40 kept       │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                                                                             │
│  Filtering Prompt (per batch):                                              │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ Query: "{user_query}"                                           │        │
│  │                                                                 │        │
│  │ For each chunk, decide if it MIGHT help answer the query.       │        │
│  │ Be GENEROUS - only reject chunks that are CLEARLY irrelevant.   │        │
│  │                                                                 │        │
│  │ Chunk A: [title] - [first 200 chars]                            │        │
│  │ Chunk B: [title] - [first 200 chars]                            │        │
│  │ Chunk C: [title] - [first 200 chars]                            │        │
│  │ Chunk D: [title] - [first 200 chars]                            │        │
│  │                                                                 │        │
│  │ Return JSON: {"keep": ["A", "C"], "reject": ["B", "D"]}         │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 4: LLM CHUNK READING                                                  │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🤖 Ministral 14B - Full Chunk Reader                            │        │
│  │                                                                 │        │
│  │ For each filtered chunk (can run in parallel):                  │        │
│  │  • Read full chunk content                                      │        │
│  │  • Extract facts relevant to query                              │        │
│  │  • Identify what information is MISSING                         │        │
│  │                                                                 │        │
│  │ Output per chunk:                                               │        │
│  │ {                                                               │        │
│  │   "chunk_id": "...",                                            │        │
│  │   "relevance": "high" | "medium" | "low",                       │        │
│  │   "facts": [{"fact": "...", "quote": "..."}],                   │        │
│  │   "missing": "description of what's not covered"                │        │
│  │ }                                                               │        │
│  │                                                                 │        │
│  │ ~15-40 chunks → ~15-40 parallel LLM calls                       │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 5: CONFIDENCE CHECK + OPTIONAL REFORMULATION                          │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🐍 Check Chunk Reading Results                                  │        │
│  │                                                                 │        │
│  │ Count relevance scores from Stage 4:                            │        │
│  │  • high_count = chunks with "high" relevance                    │        │
│  │  • medium_count = chunks with "medium" relevance                │        │
│  │  • low_count = chunks with "low" relevance                      │        │
│  │                                                                 │        │
│  │ LOW CONFIDENCE if:                                              │        │
│  │  • high_count == 0 AND medium_count < 2                         │        │
│  │  • OR (low_count > 80% of total)                                │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
│         ┌─────────┴─────────┐                                               │
│         ▼                   ▼                                               │
│    Low Confidence      High Confidence                                      │
│         │                   │                                               │
│         ▼                   │                                               │
│  ┌─────────────────┐        │                                               │
│  │ 🤖 Query        │        │                                               │
│  │ Reformulator    │        │                                               │
│  │ (Ministral 14B) │        │                                               │
│  │                 │        │                                               │
│  │ Uses aggregated │        │                                               │
│  │ "missing" info  │        │                                               │
│  │ from chunk      │        │                                               │
│  │ readers         │        │                                               │
│  └────────┬────────┘        │                                               │
│           │                 │                                               │
│           ▼                 │                                               │
│  ┌─────────────────┐        │                                               │
│  │ 🔄 RETRY:       │        │                                               │
│  │ Re-filter +     │        │                                               │
│  │ Re-read with    │        │                                               │
│  │ new query       │        │                                               │
│  │ (max 1 retry)   │        │                                               │
│  └────────┬────────┘        │                                               │
│           │                 │                                               │
│           └────────┬────────┘                                               │
│                    ▼                                                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 6: AGGREGATE & GENERATE                                               │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🐍 Aggregate Facts                                              │        │
│  │                                                                 │        │
│  │ • Collect all extracted facts (original + retry if used)        │        │
│  │ • Keep only high/medium relevance chunks                        │        │
│  │ • Deduplicate similar facts                                     │        │
│  │ • Identify consensus on "missing" info                          │        │
│  └─────────────────────────────────────────────────────────────────┘        │
│                    │                                                        │
│                    ▼                                                        │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🤖 Answer Generator (Ministral 14B)                             │        │
│  │                                                                 │        │
│  │ Input:                                                          │        │
│  │  • Original query (+ reformulated query if retry was used)      │        │
│  │  • Extracted facts (with source chunk IDs)                      │        │
│  │  • Source chunks (for citation verification)                    │        │
│  │  • Known gaps                                                   │        │
│  │                                                                 │        │
│  │ Output:                                                         │        │
│  │  • Answer with citations                                        │        │
│  │  • Acknowledgment of gaps if relevant                           │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 7: VERIFICATION                                                       │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐        │
│  │ 🤖 Faithfulness Verifier (Claude Sonnet)                        │        │
│  │                                                                 │        │
│  │ Same as embedding pipeline - verify claims against sources      │        │
│  └─────────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  🐍 FINAL OUTPUT                                                             │
│                                                                             │
│  {                                                                          │
│    "status": "answered" | "partial" | "insufficient_context",               │
│    "answer": "...",                                                         │
│    "citations": [...],                                                      │
│    "sources_used": [...],                                                   │
│    "chunks_filtered": 85,                                                   │
│    "chunks_kept": 18,                                                       │
│    "chunks_read": 18,                                                       │
│    "reformulation_used": true/false,                                        │
│    "reformulated_query": "..." or null                                      │
│  }                                                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Cost Analysis

### Single-Category Query - Fast Path (High Confidence)

| Stage | Model | Calls | Parallelism |
|-------|-------|-------|-------------|
| Query Rewriter | Ministral 14B | 1 | - |
| Scope + Category | Ministral 14B | 2 | parallel |
| Chunk Filtering | Ministral 8B | ~22 | **parallel** |
| Chunk Reading | Ministral 14B | ~20 | **parallel** |
| Generation | Ministral 14B | 1 | - |
| Faithfulness | Claude Sonnet | 1 | - |
| **Total** | | **~47 calls** | **6 sequential steps** |

### Single-Category Query - Retry Path (Low Confidence)

| Stage | Model | Calls | Parallelism |
|-------|-------|-------|-------------|
| Fast path through Chunk Reading | | ~45 | |
| Query Reformulator | Ministral 14B | 1 | - |
| Re-filter (different chunks) | Ministral 8B | ~22 | **parallel** |
| Re-read | Ministral 14B | ~15 | **parallel** |
| Generation | Ministral 14B | 1 | - |
| Faithfulness | Claude Sonnet | 1 | - |
| **Total** | | **~85 calls** | **9 sequential steps** |

### Multi-Category Query - Fast Path (High Confidence)

| Stage | Model | Calls | Parallelism |
|-------|-------|-------|-------------|
| Query Rewriter | Ministral 14B | 1 | - |
| Scope + Category | Ministral 14B | 2 | parallel |
| Chunk Filtering | Ministral 8B | ~43 | **parallel** |
| Chunk Reading | Ministral 14B | ~35 | **parallel** |
| Generation | Ministral 14B | 1 | - |
| Faithfulness | Claude Sonnet | 1 | - |
| **Total** | | **~83 calls** | **6 sequential steps** |

### Multi-Category Query - Retry Path (Low Confidence)

| Stage | Model | Calls | Parallelism |
|-------|-------|-------|-------------|
| Fast path through Chunk Reading | | ~81 | |
| Query Reformulator | Ministral 14B | 1 | - |
| Re-filter | Ministral 8B | ~43 | **parallel** |
| Re-read | Ministral 14B | ~25 | **parallel** |
| Generation | Ministral 14B | 1 | - |
| Faithfulness | Claude Sonnet | 1 | - |
| **Total** | | **~152 calls** | **9 sequential steps** |

---

## Comparison: Embedding vs No-Embedding Pipeline

| Aspect | Embedding Pipeline | No-Embedding Pipeline |
|--------|-------------------|----------------------|
| **LLM Calls (single cat)** | 6 (fast path) | ~47 |
| **LLM Calls (multi cat)** | 6-13 | ~83 |
| **Latency** | Lower | Higher (but parallel helps) |
| **Cost** | Lower | Higher |
| **Requires embedding model** | Yes | No |
| **Requires vector index** | Yes | No |
| **Deployment complexity** | Higher | Lower |
| **Recall** | Depends on embeddings | High (explicit filtering) |
| **Transparency** | Less (embedding similarity) | More (LLM decisions visible) |

---

## Key Design Decisions

### 1. Filtering Model: Ministral 8B

- Smaller/faster than 14B
- Good enough for binary relevance (yes/maybe vs definitely no)
- Cheaper per call (important given high call volume)

### 2. Batch Size: 4 chunks per batch

- Small enough for reliable output parsing
- Large enough to reduce total number of calls
- ~22 batches for single category, ~43 for multi-category

### 3. High Recall Filtering

The filtering prompt emphasizes **keeping** chunks rather than rejecting:
- "Only reject chunks that are CLEARLY irrelevant"
- "Be GENEROUS - when in doubt, keep it"
- Goal: Don't miss relevant chunks, accept some false positives

False positives get filtered out in Stage 4 (LLM reading assigns relevance scores).

### 4. Parallel Execution

Critical for acceptable latency:
- Filtering batches run in parallel
- Chunk reading runs in parallel
- Without parallelism, this pipeline would be too slow

### 5. Query Reformulation Trigger

After chunk reading, check relevance distribution:

```python
def needs_reformulation(chunk_results: list) -> bool:
    """Determine if query should be reformulated."""
    high = sum(1 for c in chunk_results if c["relevance"] == "high")
    medium = sum(1 for c in chunk_results if c["relevance"] == "medium")
    low = sum(1 for c in chunk_results if c["relevance"] == "low")
    total = len(chunk_results)

    # Trigger reformulation if:
    # - No high relevance AND fewer than 2 medium
    # - OR more than 80% are low relevance
    if high == 0 and medium < 2:
        return True
    if total > 0 and (low / total) > 0.8:
        return True
    return False
```

### 6. Reformulator Uses "Missing" Info

The query reformulator receives aggregated "missing" info from chunk readers:

```python
def reformulate_query(original_query: str, chunk_results: list) -> str:
    # Collect all "missing" fields from chunk readers
    missing_info = [c["missing"] for c in chunk_results if c.get("missing")]

    # LLM creates a new query targeting the gaps
    prompt = f"""Original query: {original_query}

Information gaps identified:
{chr(10).join(f'- {m}' for m in missing_info[:5])}

Create a NEW search query that would help find the missing information.
Keep it under 15 words. Focus on different keywords."""

    return llm_call(prompt)
```

---

## Files to Create

| File | Description |
|------|-------------|
| `src/no_embed_pipeline.py` | Main orchestrator |
| `src/chunk_filter.py` | Ministral 8B batch filtering |
| `src/chunk_loader.py` | Load chunks by category (no vectors) |
| `src/chunk_reader.py` | Ministral 14B fact extraction (shared with embedding pipeline) |
| `src/query_reformulator.py` | Query reformulation using "missing" info (shared with embedding pipeline) |

---

## Prompts

### Chunk Filter Prompt (Ministral 8B)

```
You are a relevance filter. Given a user query and a batch of document chunks,
decide which chunks MIGHT contain information to answer the query.

Be GENEROUS - only reject chunks that are CLEARLY irrelevant to the query.
When in doubt, KEEP the chunk.

Query: "{query}"

Chunks:
[A] Title: {title_a}
    Preview: {first_200_chars_a}

[B] Title: {title_b}
    Preview: {first_200_chars_b}

[C] Title: {title_c}
    Preview: {first_200_chars_c}

[D] Title: {title_d}
    Preview: {first_200_chars_d}

Return ONLY JSON: {"keep": ["A", "B"], "reject": ["C", "D"]}
```

### Chunk Reader Prompt (Ministral 14B)

```
You are a fact extractor. Read this document chunk and extract facts relevant to the query.

Query: "{query}"

Document Title: {title}
Document Content:
{full_chunk_text}

Extract:
1. FACTS: Specific facts from this chunk that help answer the query
2. RELEVANCE: How relevant is this chunk? (high/medium/low)
3. MISSING: What information would be needed to fully answer but is NOT here?

Return ONLY JSON:
{
    "chunk_id": "{chunk_id}",
    "relevance": "high|medium|low",
    "facts": [
        {"fact": "the specific fact", "quote": "exact text from chunk"}
    ],
    "missing": "what info is not covered"
}
```
