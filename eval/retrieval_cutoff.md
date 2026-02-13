# Dynamic Retrieval Cutoff — Design Rationale

## The Problem

V3's hybrid retriever (EmbeddingGemma + BM25) always returned a fixed `top_k=6` documents to the generator, regardless of how many were actually relevant. For focused queries like "what's PMI and how do I get rid of it", only 1 doc (doc_056) is relevant — but the retriever was also passing 5 irrelevant docs (mortgage notes, closing timelines, amortization) that scored lower but still made the top-6 cutoff.

**Observed impact** (from `eval/error_patterns.md`):
- Generator produced diluted, noisy answers mixing relevant and irrelevant facts
- Inference overreach: generator pulled in details from irrelevant docs and presented them as related
- Noise contamination: true facts from wrong docs mixed with real answers (e.g., "co-signer needed for first-time car loan" in a mortgage question)

## Proposals Considered

### Proposal A: Score-Gap Cutoff Only

After sorting doc scores by descending value, find the largest drop between consecutive scores. If the drop exceeds a threshold, only keep docs above the gap.

```
Scores: [0.92, 0.88, 0.45, 0.42, 0.38, 0.35]
Gaps:         0.04  0.43  0.03  0.04  0.03
                    ^^^^
Biggest gap after position 2 → keep top 2 only.
```

**Pro**: Adaptive — no magic score value, just looks at relative distribution.
**Con**: Fails on smooth score decay (no clear elbow).

### Proposal B: Relative Threshold Only

Only keep docs scoring within X% of the top doc's score.

```
Top score: 0.92  |  Ratio: 0.5  |  Cutoff: 0.46
Scores: [0.92, 0.88, 0.45, 0.42, 0.38, 0.35]
                      ^^^^  below cutoff → keep top 2
```

**Pro**: Simple, predictable.
**Con**: Requires a tuned magic number. Too aggressive = misses relevant docs. Too loose = no improvement.

### Proposal C: Combined (chosen)

Apply both filters independently and take the **stricter** (fewer docs) result, with a floor of `min_docs=1` to guarantee the generator always gets at least one document.

```
final_count = max(min_docs, min(gap_count, ratio_count))
```

**Why C is better**: Each filter catches cases the other misses.
- Score-gap catches sharp elbows (PMI: 1 great doc, gap of 0.40 to the next)
- Relative threshold catches smooth decay (where no single gap stands out but bottom docs are clearly weaker)
- The `min_docs` floor prevents returning zero docs if both filters would eliminate everything

## Parameters

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `min_docs` | 1 | Floor — always return at least this many docs |
| `gap_threshold` | 0.15 | Minimum score gap to trigger gap-based cutoff. Gaps smaller than this are considered noise in the score distribution, not a meaningful signal. |
| `score_ratio` | 0.5 | Relative threshold — docs must score at least 50% of the top doc's score. |
| `confidence_threshold` | 0.85 | If the top doc's combined score is below this, flag `low_confidence=True`. The pipeline then asks a clarifying question instead of generating from weak matches. |

### How `gap_threshold=0.15` was chosen

Scores are normalized to [0, 1] via min-max scaling within each query's candidate pool. A gap of 0.15 represents 15% of the full score range. In testing:
- Focused queries (PMI, car-before-house) produced gaps of 0.35-0.40 — well above 0.15
- Broad queries (credit scores, mortgage types) produced max gaps of 0.03-0.12 — well below 0.15
- This gives clean separation between "clear target" and "broad topic" queries

### How `score_ratio=0.5` was chosen

A doc scoring less than half the top doc's score is unlikely to be relevant when the top doc is a strong match. In testing:
- PMI: cutoff = 0.50, top noise doc at 0.60 (ratio filter kept 2, gap filter kept 1 — gap was stricter)
- Credit scores: cutoff = 0.47, lowest doc at 0.88 (all 6 kept — broad topic)
- The ratio filter primarily acts as a safety net for smooth-decay cases where gap detection doesn't trigger

## Test Results

| Query | Before (fixed top-6) | After (dynamic) | Method | Max Gap |
|-------|---------------------|-----------------|--------|---------|
| "whats PMI and how do i get rid of it" | 6 docs | **1 doc** (doc_056) | score_gap | 0.40 |
| "buying car before house bad idea?" | 6 docs | **1 doc** (doc_002) | score_gap | 0.35 |
| "how do credit scores work and how to improve them" | 6 docs | **6 docs** | (no cutoff) | 0.03 |
| "what r diff types of mortgages" | 6 docs | **6 docs** | (no cutoff) | 0.12 |

The cutoff correctly identifies focused queries (1 relevant doc) vs broad queries (many relevant docs) and adapts accordingly.

## Debug Output

Every retrieval now includes a `cutoff` field in `debug_info`:

```json
{
  "method": "score_gap",       // which filter was the binding constraint
  "kept": 1,                   // how many docs were kept
  "total_candidates": 6,       // how many were in the initial pool (top_k)
  "gap_count": 1,              // how many docs gap filter would keep
  "max_gap": 0.3979,           // the largest score drop found
  "max_gap_position": 1,       // position of the gap (1 = after first doc)
  "ratio_count": 2,            // how many docs ratio filter would keep
  "cutoff_score": 0.5,         // the absolute score threshold (ratio * top)
  "top_score": 1.0             // the top doc's normalized score
}
```

`method` tells you which filter was the binding constraint:
- `"score_gap"` — gap filter was stricter
- `"relative_threshold"` — ratio filter was stricter
- `"min_floor"` — both filters wanted fewer than `min_docs`, so the floor applied
- `"trivial"` — 0 or 1 candidates, no filtering needed

## Low-Confidence Retrieval → Clarifying Questions

### The Problem

Even after dynamic cutoff reduces the doc count, some queries are so vague that even the *best* doc is a weak match. For example, "i am so wasteful" — the user's intent doesn't map cleanly to any document. Generating an answer from weak matches produces diluted, off-topic responses.

### The Solution

A **confidence check** based on the top doc's combined score. The combined score (0.6 × normalized_embedding + 0.4 × normalized_BM25) reflects how strongly the best doc matches the query across both signals. When no doc dominates both signals, the top score drops well below 1.0.

When `top_score < confidence_threshold` (default 0.85), the pipeline:
1. Flags `low_confidence=True` in retrieval debug
2. Skips normal generation
3. Calls `generate_clarification()` — a lightweight LLM call that produces a short clarifying question using the candidate doc titles as topic hints
4. Returns `status: "needs_clarification"` with the clarifying question as the answer

### Why 0.85?

Min-max normalization inflates scores when the category pool is small. With banking-only filtering (~30 chunks), a vague query like "i am so wasteful" gets a top score of ~0.82. With a larger pool (banking + credit-cards), the same query scores ~0.64. The threshold must account for this inflation.

Observed top scores:
| Query | Categories | Top Score | Should Clarify? |
|-------|-----------|-----------|-----------------|
| "whats PMI" | mortgage | 1.0 | No |
| "buying car before house" | auto, mortgage | 0.995 | No |
| "credit scores" | credit-cards | 0.94 | No |
| "help me with money" | banking | 0.97 | No (doc_021 is a strong match) |
| "i am so wasteful" | banking | 0.82 | Yes |

At 0.85, the threshold cleanly separates "strong match exists" from "nothing matches well".

### Clarifying Question Generation

`generate_clarification()` in `src/v3/generator.py`:
- Receives the query + top candidate doc titles (not full text — keeps prompt small)
- Uses a specialized prompt that asks the LLM to acknowledge the user's words, suggest 2-3 specific topics, and keep it conversational
- Explicitly told NOT to mention internal system details ("documents", "search", etc.)
- Returns `{clarifying_question, suggested_topics, status: "needs_clarification"}`
- Fast: ~1-2s (short prompt, short response)

Example output for "i am so wasteful":
```
Answer: "Do you mean you struggle with spending more than you planned or just want
        to save more for future goals?"
Topics: ["Creating a household budget to track your spending",
         "Budgeting for your short- and long-term plans to reduce wasteful spending"]
```

### Pipeline Flow

```
Query → Scope → Retrieval → [low_confidence?]
                                ├── Yes → Clarification LLM call → return needs_clarification
                                └── No  → ARQ Generation → [Optional Verification] → return answer
```

### Files Changed

- `src/v3/retriever.py` — `confidence_threshold` param in `_dynamic_cutoff()`, `low_confidence` in cutoff_info
- `src/v3/generator.py` — new `CLARIFICATION_PROMPT`, new `generate_clarification()` function
- `src/v3/pipeline.py` — imports `generate_clarification`, branches on `low_confidence` after retrieval

## Implementation

Changes across 3 files in `src/v3/`:
- `retriever.py`: `_dynamic_cutoff()` with score-gap + relative threshold + confidence check
- `generator.py`: `generate_clarification()` for low-confidence queries
- `pipeline.py`: branches on `low_confidence` flag after retrieval step

## Future Tuning

If the defaults need adjustment:
1. Run the full golden eval set (28 queries) and check `cutoff.kept` vs expected relevant doc count
2. If too aggressive (dropping relevant docs): lower `gap_threshold` (e.g., 0.20) or lower `score_ratio` (e.g., 0.4)
3. If too permissive (still passing noise): raise `gap_threshold` (e.g., 0.12) or raise `score_ratio` (e.g., 0.6)
4. Consider raising `min_docs` to 2 if single-doc answers feel too narrow
5. If clarification triggers too often: lower `confidence_threshold` (e.g., 0.80)
6. If clarification doesn't trigger on vague-enough queries: raise `confidence_threshold` (e.g., 0.90)
