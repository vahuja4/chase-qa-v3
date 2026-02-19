# Agentic RAG Implementation Plan

## Overview

Implementation plan for the embedding-based agentic RAG pipeline. Organized by component, each with its own tests.

---

## Component 1: Confidence Check

**File:** `src/confidence.py`

**Type:** 🐍 Python only (no LLM)

**Description:**
Analyzes reranker scores to determine if retrieval quality is sufficient. Triggers agentic retry when confidence is low.

### Implementation

```python
def check_retrieval_confidence(reranked_results: list) -> dict:
    """
    Determine if retrieval quality is sufficient.

    Args:
        reranked_results: List of chunks with 'rerank_score' field

    Returns:
        {
            "confident": bool,
            "reason": str,  # "sufficient", "top_result_weak", "few_relevant_chunks"
            "top_score": float,
            "num_relevant": int  # chunks with score >= 5
        }
    """
```

**Logic:**
- High confidence: `top_score >= 7` AND `num_relevant >= 3`
- Low confidence: otherwise

### Tests

| Test Case | Input | Expected |
|-----------|-------|----------|
| High confidence | scores [9, 8, 7, 6, 5] | confident=True |
| Low - weak top | scores [4, 3, 3, 2, 1] | confident=False, reason="top_result_weak" |
| Low - few relevant | scores [9, 4, 3, 2, 1] | confident=False, reason="few_relevant_chunks" |
| Empty results | [] | confident=False, reason="no_results" |
| Borderline | scores [7, 5, 5, 4, 3] | confident=True (exactly meets threshold) |

**Test file:** `tests/test_confidence.py`

---

## Component 2: Dynamic Top-K

**File:** `src/retriever.py` (modify existing)

**Type:** 🐍 Python only

**Description:**
Returns different number of chunks based on category count.

### Implementation

```python
def get_top_k(categories: list) -> int:
    """Determine chunk count based on category spread."""
    if len(categories) == 1:
        return 7  # single category: 6-8 range
    else:
        return 11  # multi-category: 10-12 range
```

### Tests

| Test Case | Input | Expected |
|-----------|-------|----------|
| Single category | ["mortgage"] | 7 |
| Two categories | ["mortgage", "credit-cards"] | 11 |
| Three categories | ["mortgage", "credit-cards", "banking"] | 11 |
| Empty (edge case) | [] | 7 (default to single) |

**Test file:** `tests/test_retriever.py` (add to existing)

---

## Component 3: LLM Chunk Reader

**File:** `src/chunk_reader.py`

**Type:** 🤖 LLM (Ministral 14B)

**Description:**
Reads chunks and extracts structured facts + identifies information gaps.

### Implementation

```python
CHUNK_READER_PROMPT = """..."""

def read_chunk(query: str, chunk: dict) -> dict:
    """
    Extract facts and identify gaps in a single chunk.

    Args:
        query: User's question
        chunk: Dict with 'title', 'text', 'chunk_id'

    Returns:
        {
            "chunk_id": str,
            "relevance": "high" | "medium" | "low",
            "facts": [{"fact": str, "quote": str}],
            "missing": str  # what info is not covered
        }
    """

def read_chunks_parallel(query: str, chunks: list) -> list:
    """Read multiple chunks in parallel."""
```

### Tests

| Test Case | Input | Expected |
|-----------|-------|----------|
| Relevant chunk | query="what is APY", chunk about APY | relevance="high", facts non-empty |
| Irrelevant chunk | query="what is APY", chunk about car loans | relevance="low", facts empty |
| Partial match | query="APR vs APY", chunk only about APY | relevance="medium", missing mentions APR |
| Malformed response | LLM returns invalid JSON | Graceful fallback, relevance="low" |

**Test file:** `tests/test_chunk_reader.py`

---

## ~~Component 4: Query Reformulator~~ (DROPPED)

**Status:** ❌ Dropped after reviewing Outerport blog approach.

**Reason:** The chunk reader extracts facts from multiple chunks, which collectively provide enough information for the generator. Query reformulation adds complexity without clear benefit. Can be revisited if eval shows retrieval gaps.

---

## Component 5: Parallel Scope + Category

**File:** `src/pipeline.py` (modify existing)

**Type:** 🐍 Python orchestration, 🤖 LLM calls

**Description:**
Run scope check and category detection in parallel.

### Implementation

```python
from concurrent.futures import ThreadPoolExecutor

def run_preprocessing_parallel(query: str) -> dict:
    """
    Run scope check and category detection in parallel.

    Returns:
        {
            "in_scope": bool,
            "scope_reason": str,
            "categories": list,
            "suggested_followup": str | None
        }
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        scope_future = executor.submit(check_scope, query)
        category_future = executor.submit(detect_categories, query)

        scope_result = scope_future.result()
        categories = category_future.result()

    # If OOS, discard categories
    if not scope_result["in_scope"]:
        return {
            "in_scope": False,
            "scope_reason": scope_result["reason"],
            "categories": [],  # discarded
            "suggested_followup": scope_result["suggested_followup"]
        }

    return {
        "in_scope": True,
        "scope_reason": scope_result["reason"],
        "categories": categories,
        "suggested_followup": None
    }
```

### Tests

| Test Case | Input | Expected |
|-----------|-------|----------|
| In scope | "what is a credit score" | in_scope=True, categories populated |
| Out of scope | "should I buy Tesla stock" | in_scope=False, categories=[] |
| Parallel timing | Any query | Both calls complete, timing < 2x single call |

**Test file:** `tests/test_pipeline.py` (add to existing)

---

## Component 6: Enriched Generator

**File:** `src/generator.py` (modify existing)

**Type:** 🤖 LLM (Ministral 14B)

**Description:**
Modified generator that accepts extracted facts and gap information from agentic path.

### Implementation

```python
def generate_response_enriched(
    query: str,
    chunks: list,
    detected_categories: list = None,
    extracted_facts: list = None,  # NEW
    known_gaps: str = None  # NEW
) -> dict:
    """
    Generate response with optional enriched context from agentic path.

    Args:
        query: User's question
        chunks: Retrieved chunks
        detected_categories: For suggested followup
        extracted_facts: Pre-extracted facts from chunk reader (optional)
        known_gaps: What info is missing (optional)
    """
```

### Tests

| Test Case | Input | Expected |
|-----------|-------|----------|
| Without enrichment | chunks only | Works as before |
| With facts | chunks + extracted_facts | Uses facts as hints |
| With gaps | chunks + known_gaps | Acknowledges gaps in answer |
| Full enrichment | chunks + facts + gaps | Complete enriched response |

**Test file:** `tests/test_generator.py` (add to existing)

---

## Component 7: Pipeline Integration

**File:** `src/pipeline.py` (modify existing)

**Type:** 🐍 Python orchestration

**Description:**
Integrate all components into the main pipeline with agentic retry path.

### Implementation

```python
def answer(self, query: str, conversation_history: list = None) -> dict:
    """
    Main pipeline entry point with agentic retry.

    Flow:
    1. Pre-processing (acronym, rewrite, scope+category parallel)
    2. Retrieval (parallel across categories, merge, rerank)
    3. Confidence check
    4. If low confidence:
       a. LLM chunk reading (parallel)
       b. Query reformulation
       c. Re-retrieve + re-rank
    5. Generation (enriched if agentic path taken)
    6. Verification
    7. Return response
    """
```

### Tests

| Test Case | Query | Expected Path |
|-----------|-------|---------------|
| Easy query, high confidence | "what is a credit score" | Fast path, no retry |
| Hard query, low confidence | "compare FHA and conventional loans" | Agentic path, retry triggered |
| Multi-category | "how does credit affect mortgage" | Parallel retrieval, dynamic top_k=11 |
| Out of scope | "best stocks to buy" | Early return, no retrieval |
| Retry improves result | Query with poor initial retrieval | Better answer after retry |

**Test file:** `tests/test_pipeline_integration.py`

---

## Implementation Order (Sequential)

Each phase must pass all tests before moving to the next.

```
┌─────────────────────────────────────────────────────────────────┐
│  Phase 1: Confidence Check                                 ✅    │
│  └─ Implement src/confidence.py                                  │
│  └─ Write tests/test_confidence.py                               │
│  └─ ✅ All 5 test cases pass                                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 2: Dynamic Top-K                                    ✅    │
│  └─ Modify src/retriever.py (add get_top_k)                      │
│  └─ Add tests to tests/test_retriever.py                         │
│  └─ ✅ All 4 test cases pass                                     │
│  └─ ✅ Existing retriever tests still pass                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 3: Parallel Scope + Category                        ✅    │
│  └─ Modify src/pipeline.py (add run_preprocessing_parallel)      │
│  └─ Add tests to tests/test_pipeline.py                          │
│  └─ ✅ All 3 test cases pass                                     │
│  └─ ✅ Existing pipeline tests still pass                        │
│  └─ ✅ BONUS: Fixed scope check markdown fence bug               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 4: LLM Chunk Reader                                 ✅    │
│  └─ Implement src/chunk_reader.py                                │
│  └─ Write tests/test_chunk_reader.py                             │
│  └─ ✅ All 4 test cases pass                                     │
│  └─ ✅ Manual test: hard query (APR vs APY) works correctly      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 5: Enriched Generator                                ✅    │
│  └─ Modify src/generator.py (add enriched input support)         │
│  └─ Add tests to tests/test_generator.py                         │
│  └─ ✅ All 4 test cases pass                                     │
│  └─ ✅ Existing generator tests still pass                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Phase 6: Pipeline Integration                              ✅    │
│  └─ Modify src/pipeline.py (integrate agentic path)              │
│  └─ ✅ Pipeline tests pass (in-scope, out-of-scope, conversation)│
│  └─ ✅ Agentic path triggers on low confidence                   │
│  └─ ✅ Extracted facts passed to generator                       │
│  └─ ✅ retrieval_confidence included in response                 │
└─────────────────────────────────────────────────────────────────┘
```

| Phase | Component | Effort | Status |
|-------|-----------|--------|--------|
| 1 | Confidence Check | Low | ✅ Complete |
| 2 | Dynamic Top-K | Low | ✅ Complete |
| 3 | Parallel Scope + Category | Low | ✅ Complete |
| 4 | LLM Chunk Reader | Medium | ✅ Complete |
| ~~5~~ | ~~Query Reformulator~~ | ~~Medium~~ | ❌ Dropped |
| 5 | Enriched Generator | Medium | ✅ Complete |
| 6 | Pipeline Integration | Medium | ✅ Complete |

**Note:** Query Reformulator was dropped after reviewing the Outerport blog approach. The chunk reader extracts facts from multiple chunks, which collectively provide enough information for the generator. Reformulation adds complexity without clear benefit.

---

## Test Execution Plan

### Unit Tests (per component)

```bash
# Run individual component tests
pytest tests/test_confidence.py -v
pytest tests/test_chunk_reader.py -v
pytest tests/test_query_reformulator.py -v
pytest tests/test_generator.py -v
pytest tests/test_retriever.py -v
```

### Integration Tests

```bash
# Run full pipeline integration tests
pytest tests/test_pipeline_integration.py -v
```

### End-to-End Eval

```bash
# Run evaluation suite comparing fast path vs agentic path
python eval/run_evaluation.py --eval-set eval/hard_eval_set.json
```

### Metrics to Track

| Metric | Baseline (no agentic) | Target (with agentic) |
|--------|----------------------|----------------------|
| Pass rate (easy queries) | 75% | 75% (no regression) |
| Pass rate (hard queries) | ~40% | 60%+ |
| Avg latency (easy) | ~3s | ~3s (no change) |
| Avg latency (hard) | ~3s | ~6s (acceptable) |
| Retry trigger rate | N/A | ~20% of queries |

---

## Files Summary

| File | Action | Status |
|------|--------|--------|
| `src/confidence.py` | **Create** | ✅ Done |
| `src/chunk_reader.py` | **Create** | ✅ Done |
| `src/retriever.py` | **Modify** | ✅ Done (get_top_k) |
| `src/pipeline.py` | **Modify** | ✅ Done (agentic path integrated) |
| `src/generator.py` | **Modify** | ✅ Done (enriched input) |
| `tests/test_confidence.py` | **Create** | ✅ Done |
| `tests/test_chunk_reader.py` | **Create** | ✅ Done |
| `tests/test_retriever.py` | **Create** | ✅ Done |
| `tests/test_pipeline.py` | **Create** | ✅ Done |
| `tests/test_generator.py` | **Modify** | ✅ Done (enriched input tests) |
