# Chase Q&A Project - Claude Context

## Project Overview
A conversational Q&A system for Chase Bank financial education content using RAG (V3 pipeline).

## Data Characteristics
- **307 documents** across 4 categories: auto(47), banking(37), credit-cards(59), mortgage(164)
- Corpus scraped from chase.com/personal/education
- **Categories**: auto, banking, credit-cards, mortgage

---

## V3 Architecture (Active Pipeline)

### Design Principles
1. **Embedding-based retrieval** — EmbeddingGemma + BM25 hybrid (no LLM calls for retrieval)
2. **Semantic chunking** — 2-3 chunks per doc with LLM contextual headers (one-time preprocessing)
3. **LLM listwise reranking** — Claude Haiku reranker with relevance rubric
4. **Multi-hop decomposition** — Parallel sub-query retrieval + per-subquery reranking
5. **Speed priority** — ~12-14s warm latency (retrieval ~150ms, rerank ~3s, generation ~7-10s)

### Pipeline Stages

```
0. QUERY REWRITING                    0-1 calls    acronym expansion + multi-turn resolution
1. SCOPE + CATEGORY ── parallel ──    3 calls      scope check, query decomposition, vague detection
   DECOMPOSITION ── parallel ──                     (all parallel, single wall-clock LLM call)
   VAGUE DETECTION
2. EMBEDDING + BM25 RETRIEVAL         0 calls      ~150ms (per sub-query, merged)
3. LLM RERANKING (Haiku)              1 call       ~3s (listwise with relevance rubric)
4. GENERATION (Ministral 14B)         1 call       ~7-10s (ARQ with claims + inferences)
5. VERIFICATION (optional)            0-N calls    skipped by default
```

### Multi-hop Strategies
- **per_subquery_rerank** (default for decomposed queries) — retrieve+rerank each sub-query independently, merge top results
- **map_reduce** — full sub-pipeline per sub-query, then synthesize
- **merged** (default for single-hop) — retrieve_multi + rerank against full query

### Embedding Model: google/embeddinggemma-300m
- 768-dim, 308M params, runs on CPU (~17s cold load, ~0.3s subsequent)
- Task prefixes: `task: search result | query: {text}` for queries
- Doc format: `title: {title} | text: {contextual_header}\n{chunk}`
- **Gated model** — requires HF_TOKEN in .env

### Retrieval Details
- Hybrid: 0.8 embedding cosine similarity + 0.2 BM25 (stopword-removed tokenizer)
- Per sub-query retrieval, merged by max score per doc, top_k=10
- Candidate strategy: "doc" (all chunks from top-10 docs)

### LLM Reranker (Claude Haiku)
- Listwise format: letter IDs (A-J), permutation output, explicit relevance rubric
- Retrieval scores injected (InsertRank technique), sub-query context for multi-hop
- ~3s per rerank call (10 candidates → top 6)

### Shared V2 Modules
V3 reuses three modules from `src/v2/`:
- `scope.py` — scope check + category detection + vague detection
- `selector.py` — document loading utilities
- `verifier.py` — optional per-claim verification

---

## Project Structure

### Source Code
```
src/
  __init__.py
  llm_client.py          # LLM backend abstraction (Together API / Anthropic)
  query_rewriter.py      # acronym expansion + multi-turn resolution
  v2/
    __init__.py           # exports scope, selector, verifier
    scope.py              # scope + category + vague detection
    selector.py           # document loading + category filtering
    verifier.py           # per-claim verification
  v3/
    __init__.py
    pipeline.py           # main orchestration
    retriever.py          # hybrid retrieval: embedding + BM25
    llm_reranker.py       # Claude Haiku listwise reranker
    generator.py          # ARQ generation with claims + inferences
    decomposer.py         # query decomposition for multi-hop
    compressor.py         # context compression (EXIT / DGCC)
    embeddings.py         # EmbeddingGemma utilities
    few_shot_examples.py  # dynamic few-shot selection by query type
```

### Web App
```
app.py                    # Flask server (V3 pipeline only)
templates/
  index.html              # Chat UI with pipeline step visibility + judge scoring
```

### Data
```
data/
  documents.json              # 307 docs (full corpus — used by eval generation + scraper)
  documents_with_metadata.json  # 63 docs with summary + questions (used by app.py via v2.selector)
  v3_chunks.json              # 156 chunks with contextual headers (deduped from 307 docs)
  v3_embeddings.npz           # pre-computed 768-dim embeddings (156 chunks)
  content_graph.json          # article relationship graph
```

### Scripts
```
scripts/
  build_v3_chunks.py         # chunk docs + generate LLM contextual headers
  build_v3_embeddings.py     # embed chunks with EmbeddingGemma
  crawler.py                 # async Playwright web crawler for chase.com
  scrape_missing_articles.py # find + crawl missing articles, merge into documents.json
  build_content_graph.py     # build article relationship graph
```

### Evaluation
```
eval/
  run_retrieval_eval.py           # pool recall, hit rate, MRR evaluation
  run_rubric_eval.py              # per-criterion grading via Claude Haiku
  generate_expanded_eval.py       # generate new eval queries from corpus
  generate_rubrics.py             # generate rubrics from golden answers
  prompts/
    generate_eval_set.md          # eval generation prompt template
  expanded/                       # individual expanded eval set files
  # Eval sets:
  dev_eval_set.json               # 28 queries (original 63 docs)
  test_eval_set.json              # 26 queries (original 63 docs)
  held_out_eval_set.json          # 50 queries
  hard_eval_set.json              # 130 queries
  multihop_eval_set.json          # 100 queries
  expanded_eval_set.json          # 318 queries (covers 186/307 docs)
  rubrics.json                    # grading rubrics
  held_out_rubrics.json
  # Result files:
  retrieval_eval_results.json
  expanded_retrieval_eval_results.json
  held_out_retrieval_eval_results.json
  rubric_eval_results.json
  held_out_rubric_eval_results.json
  adversarial_rewrites_results.json
```

### Docs
```
docs/                         # archived planning docs (not active)
DESIGN_DOC.md                 # high-level design document
README.md                     # project readme
```

---

## LLM Configuration

### Together API (default for Ministral 14B)
```bash
TOGETHER_API_KEY=your_key_here
```
Uses `mistralai/Ministral-3-14B-Instruct-2512` (128K context) for scope, decomposition, vague detection, generation.

### Anthropic API (for Haiku reranker + eval judge)
```bash
ANTHROPIC_API_KEY=your_key_here
```
Uses Claude Haiku for LLM reranking and rubric evaluation.

### Key File
- `src/llm_client.py` — backend abstraction

---

## Evaluation Framework

### Philosophy
- Use **different model** (Claude Haiku) for evaluation judging
- **Binary judgments only** — no numeric scales
- **Per-criterion grading** via rubrics generated from golden answers

### Two eval types
1. **Retrieval eval** (`run_retrieval_eval.py`) — pool recall, hit rate, MRR
2. **Rubric eval** (`run_rubric_eval.py`) — per-criterion answer quality grading

### Eval generation (two-pass)
1. **Pass 1**: Generate queries with metadata — `golden_answer: "DO NOT WRITE YET"`
2. **Pass 2**: Feed ONLY cited source docs → LLM writes golden answer grounded to doc text

---

## Categories
- `auto` — car buying, selling, leasing, financing, maintenance
- `banking` — savings, checking, CDs, budgeting
- `credit-cards` — credit scores, rewards, building credit, interest/APR, Chase cards
- `mortgage` — buying, financing, finding, owning, managing

---

## Common Pitfalls

### 1. Working Directory
Always run from `/Users/vishal/Desktop/chase_qa`

### 2. LLM Response Parsing
Ministral sometimes wraps JSON in markdown fences. Always strip:
```python
if text.startswith("```"):
    text = re.sub(r'^```(?:json)?\s*\n?', '', text)
    text = re.sub(r'\n?```\s*$', '', text)
```

Also: use `json.loads(text, strict=False)` — Ministral puts literal newlines in JSON string values. `_parse_json_robust()` in generator.py handles edge cases.

### 3. Null vs Missing in Dict
`dict.get("key", default)` returns value even if None. Use:
```python
value = d.get("key") or default
```

### 4. numpy types not JSON serializable
Always cast `numpy.bool_` / `numpy.float32` with `bool()` / `float()` before JSON output.

### 5. EmbeddingGemma is gated
Requires `HF_TOKEN` in `.env`. Cold load on CPU takes ~17s, subsequent queries ~0.3s.

---

## Key Learnings

### Retrieval
- BM25 noise on small same-category corpora: shared vocabulary inflates scores → stopword removal helps
- Category filter on retrieval hurts multi-hop: cross-category queries get relevant docs filtered out
- Pool recall is the ceiling for final recall — improving retrieval matters more than reranking

### Reranking
- Cross-encoder models (MiniLM, Granite) over-index on topical similarity
- LLM listwise reranker with explicit rubric discriminates much better
- Best practices: letter IDs (not numbers), permutation format, specificity criteria in rubric, inject retrieval scores (InsertRank), include sub-queries for multi-hop

### Chunking
- Near-duplicate docs (templated articles) waste reranker slots — dedup to slim unique-content chunks
- doc_031-037 were deduplicated: 15 chunks (29K chars) → 7 slim chunks (3K chars)

### Architecture
- Parallel execution is essential — independent LLM calls always run together via ThreadPoolExecutor
- Binary judgments > numeric scores for LLM decisions
- Confidence-aware OOS gating: high/medium confidence → reject; low confidence → let retrieval verify
