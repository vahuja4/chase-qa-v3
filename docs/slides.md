# Chase Q&A Pipeline — Architecture & Roadmap

---

## Slide 1: Two Architectures — Strengths & Weaknesses

### V2: LLM Document Selection

```
Query → Rewrite → Scope/Category → LLM selects docs (9 parallel calls) → Extract facts → Generate → Verify
```

| Strengths | Weaknesses |
|-----------|------------|
| Understands semantic intent — finds budgeting docs for "car payment → house affordability" | Evaluates each doc independently — no concept of how docs connect |
| Rich context per doc (summary, questions, excerpt) | ~9 parallel LLM calls for selection alone (34 candidates / 4 per batch) |
| Handles vague/colloquial queries well | Pulls near-duplicates (7 credit score guides) — mitigated with dedup |
| Consistent quality across query types | Misses multi-hop connections (e.g., "590 credit score" doc for auto loan rate query) |

**Avg latency: ~30s | Avg docs selected: 6-9 (after dedup)**

### Graph-RAG: Knowledge Graph Retrieval

```
Query → Rewrite → Scope/Category → Extract entities (1 LLM call) → Graph traversal (zero LLM) → Extract facts → Generate → Verify
```

| Strengths | Weaknesses |
|-----------|------------|
| Multi-hop discovery — follows `credit score → interest rate → auto loan` across docs | Vague queries return zero entities ("handle extra cash") |
| Only 1 LLM call for selection (vs 9) — faster by ~4-6s | Quality depends on entity extraction from query |
| Finds docs through concept relationships that LLM selection misses | Graph is static — new docs require re-extraction |
| 645 entities, 1425 edges, 6 relationship types | Keyword fallback is imprecise when entity extraction fails |

**Avg latency: ~24s | Docs selected: always 6 (graph traversal cap)**

### Head-to-Head (6 multi-hop queries)

| Metric | V2 | Graph-RAG |
|--------|-----|-----------|
| Better answer | 2 wins | 2 wins |
| Tied | 2 | 2 |
| Overlap in doc selection | Only 2-4 docs in common (out of 6-9 each) |
| Unique docs found | Different docs — complementary, not redundant |

**Key insight: They find different documents. Overlap is only 15-30%.**

---

## Slide 2: Future Improvements

### 1. Hybrid Pipeline (Highest Impact)

Combine both retrieval methods — run in parallel, union the docs, deduplicate.

```
                    ┌─ LLM Selection (semantic) ──┐
Query → Scope ──────┤                              ├── Union + Dedup → Extract → Generate → Verify
                    └─ Graph Traversal (structural)┘
```

| What | Detail |
|------|--------|
| **Why** | Union captures both semantic + structural matches. 70-85% of docs are unique to one method |
| **Latency** | No added cost — both run in parallel. `max(LLM, Graph)` not `sum` |
| **Challenge** | Union is 10-14 docs. Need smart ranking to pick best 6-8 for extraction |
| **Ranking options** | Prioritize overlap (both methods agree), then fill from each side |

### 2. Graph-Enriched Selection

Pass knowledge graph metadata (entities + relationships) into the LLM selector prompt.

```
Before: [doc] Title + Summary + Questions + Excerpt
After:  [doc] Title + Summary + Questions + Excerpt + Concepts + Connections
              "credit score, interest rate, auto loan..."
              "credit score --[affects]--> interest rate"
```

| What | Detail |
|------|--------|
| **Why** | Helps selector understand doc relevance through relationship chains |
| **Example** | "Does X affect Y?" → doc with `X --[affects]--> Y` is clearly relevant |
| **Challenge** | Larger prompts, needs careful token budgeting |

### 3. Pre-extracted Fact Cache

Extract facts from all 63 docs offline (not at query time). At query time, select relevant pre-extracted facts.

| What | Detail |
|------|--------|
| **Why** | Eliminates extraction stage (~8-12s). Generation becomes the only bottleneck |
| **Trade-off** | Pre-extracted facts aren't query-specific — may include noise |
| **When** | Corpus grows beyond ~100 docs where per-query extraction is too slow |

### 4. LLM-Based Semantic Cache

Cache query→answer pairs. Use LLM to match semantically equivalent queries.

| What | Detail |
|------|--------|
| **Why** | "Credit score for mortgage?" ≈ "Min score to buy house?" — 8x speedup on cache hit |
| **Status** | Prototype built, tested. On hold pending purge strategy decisions |

### Priority Order

```
1. Hybrid Pipeline          — biggest quality gain, zero latency cost
2. Graph-Enriched Selection — improves LLM selector accuracy
3. Fact Cache               — biggest latency gain, needed at scale
4. Semantic Cache            — operational optimization
```

---

*V2 optimized for: semantic understanding, consistent quality*
*Graph-RAG optimized for: multi-hop queries, structural discovery*
*Hybrid: best of both — complementary retrieval with zero latency penalty*
