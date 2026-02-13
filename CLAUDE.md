# Chase Q&A Project - Claude Context

## Project Overview
A conversational Q&A system for Chase Bank financial education content using RAG.

## Data Characteristics
- **63 documents** (not 340 - that was chunks)
- **Largest doc: ~3,600 tokens** - all docs fit easily in context
- **All docs combined: ~85K tokens** - could fit entire corpus in one call
- **Categories**: banking, credit-cards, mortgage, auto

This means: **no chunking needed**. Documents are small enough for full-document processing.

---

## V2 Architecture (Current)

### Design Principles
1. **Document-level, not chunks** - Avoids chunk boundary issues
2. **LLM-based retrieval** - More accurate than embeddings for small corpus
3. **Extract-then-generate** - Facts with quotes create verifiable chain
4. **Per-claim verification** - Each claim traced to fact traced to source

### Pipeline Stages

```
0. QUERY REWRITING          0-1 calls    acronym expansion + multi-turn resolution
1. SCOPE + CATEGORY         1 call       combined (was 2 parallel, now 1)
2. DOCUMENT SELECTION       ~4 calls     parallel (4 docs/batch, boolean)
3. EXTRACTION               N calls      parallel (1/doc, max 6 docs)
4. SUFFICIENCY CHECK        0 calls      logic only
5. GENERATION               1 call       ARQ with claims + inferences
6. VERIFICATION             M calls      parallel (1/claim, claims only)
```

**Typical timing: ~27-30s** (generation is bottleneck due to ARQ structured output)

### Stage Details

**0. Query Rewriting**
- Expands acronyms (APR, PMI, etc.)
- Resolves multi-turn references ("What about for FHA?" → full question)

**1. Scope + Category (combined)**
- Single LLM call does both scope check AND category detection
- Returns: `{in_scope, reason, categories, suggested_followup}`

**2. Document Selection (batched, parallel)**
- Input: query + doc metadata, 3-4 docs per batch
- Output: boolean per doc - "does this doc help answer the query?"
- Collect ALL docs that apply (not top-k)

Each doc shows the selector:
- **Title**: Document title
- **Summary**: 1-2 sentence summary (precomputed by Claude)
- **Questions**: 5 questions the doc can answer (precomputed by Claude)
- **Excerpt**: Query-relevant sentence extracted at runtime

Metadata is precomputed once via `scripts/generate_doc_metadata.py` and stored in `data/documents_with_metadata.json`.

**3. Extraction (1 call per doc, parallel)**
- Input: query + full document
- Output:
```json
{
  "doc_id": "credit-scores-101",
  "facts": [
    {
      "fact": "Conventional mortgages require minimum 620 credit score",
      "quote": "Most conventional lenders require a minimum credit score of 620"
    }
  ]
}
```
- `quote` must be **exact substring** from document (verifiable)
- `fact` is normalized statement derived from quote
- Only extract facts relevant to query

**4. Sufficiency Check**
- If no facts extracted → `insufficient_context`
- If facts exist → proceed to generation

**5. Generation (ARQ)**
- Input: query + extracted facts ONLY (not raw docs)
- Output: structured JSON with:
  - `answer`: Response with [fact_index] citations
  - `claims`: Statements directly supported by facts (verifiable)
  - `inferences`: Logical conclusions acknowledged as not directly stated
  - `gaps`: What information is missing
- Uses ARQ (Attentive Reasoning Queries) for structured output
- Takes ~8-10s due to complex structured output

**6. Verification (1 call per claim, parallel)**
- Only verifies `claims`, NOT `inferences`
- Check: claim supported by cited fact?
- Check: fact traceable to quote in source?
- Two-level grounding: claim → fact → source
- Inferences are flagged but not verified (by design - they're acknowledged logical leaps)

### Key Files (V2)
```
src/v2/
  pipeline.py      # main orchestration
  scope.py         # scope + category detection (combined in 1 call)
  selector.py      # LLM document selection (batched, 4 docs/batch)
  extractor.py     # fact extraction with quotes
  generator.py     # ARQ generation with claims + inferences
  verifier.py      # per-claim verification
  cache.py         # LLM-based semantic cache (ON HOLD)
  graph.py         # content graph utilities
app.py             # Flask web interface
templates/
  index.html       # Chat UI with pipeline step visibility
scripts/
  generate_doc_metadata.py  # one-time: generate summaries + questions per doc
  build_content_graph.py    # one-time: crawl pages, build link graph
data/
  documents.json              # full documents (combined from chunks)
  documents_with_metadata.json  # docs + summary + questions (used by selector)
  content_graph.json          # nodes + edges (body_link, semantic_similarity)
  query_cache.json            # semantic cache storage (ON HOLD)
```

### Content Graph

The content graph captures relationships between articles:

**Nodes**: 63 articles (url, title, category, headings)

**Edges** (118 total):
- `body_link` (107): Editorial hyperlinks in article body (strong signal)
- `semantic_similarity` (11): Cross-category pairs with embedding sim > 0.6

**Category Connectivity**:
```
         auto  banking  credit  mortgage
auto       94        0       9         1
banking     0       50       1         0
credit      9        1      32         0
mortgage    1        0       0        38
```

**Use Cases**:
1. **Gap Analysis**: Map failed queries to graph - if no node matches, it's a corpus gap
2. **Retrieval Expansion**: 1-hop traversal to find related docs across categories
3. **Query Routing**: Dense clusters = rich content; isolated nodes = set expectations

---

## V3 Architecture (Embedding Pipeline)

### Design Principles
1. **Embedding-based retrieval** - EmbeddingGemma + BM25 hybrid (no LLM calls for retrieval)
2. **Semantic chunking** - 2-3 chunks per doc with LLM contextual headers (one-time preprocessing)
3. **Direct generation** - No fact extraction, no ARQ — pass docs directly to generator
4. **Speed priority** - Target <10s latency (measured: 3.5-5s warm)

### Pipeline Stages

```
1. SCOPE + CATEGORY         1 call       reused from V2
2. EMBEDDING + BM25         0 calls      ~300ms (embedding cosine sim + BM25, chunk→doc mapping)
3. GENERATION               1 call       ~2-3s (simplified, no ARQ/fact extraction)
4. VERIFICATION (optional)  0-N calls    skipped by default
```

**Typical timing: ~3.5-5s** (warm model, verification off)

### Embedding Model: google/embeddinggemma-300m
- 768-dim, 308M params, runs on CPU
- Task prefixes: `task: search result | query: {text}` for queries
- Doc format: `title: {title} | text: {contextual_header}\n{chunk}`
- Requires HF_TOKEN (gated model)

### Preprocessing (One-time)
1. `scripts/build_v3_chunks.py` — Split 63 docs → 164 chunks, generate LLM contextual headers
2. `scripts/build_v3_embeddings.py` — Encode chunks with EmbeddingGemma → `data/v3_embeddings.npz`

### Key Files (V3)
```
src/v3/
  pipeline.py      # orchestration (reuses V2 scope, query rewriter)
  retriever.py     # hybrid retrieval: embedding + BM25, chunk→doc mapping
  generator.py     # simplified generation (no fact extraction)
  embeddings.py    # EmbeddingGemma utilities (load, encode, cosine sim)
scripts/
  build_v3_chunks.py       # one-time: chunk docs + generate contextual headers
  build_v3_embeddings.py   # one-time: embed chunks with EmbeddingGemma
data/
  v3_chunks.json           # 164 chunks with contextual headers
  v3_embeddings.npz        # pre-computed 768-dim embeddings
```

### UI
Pipeline comparison mode now shows V3 as a third panel alongside V2 and Graph-RAG.

---

## V1 Architecture (Legacy)

The original chunk-based architecture in `src/`. Kept for reference.

### Why V1 Was Complex
- Chunking created artificial boundaries
- Embeddings less accurate than LLM for relevance
- Confidence-based retry added complexity
- Reranking was a workaround for poor initial retrieval

### V1 Files (Legacy)
- `src/pipeline.py` - Chunk-based orchestration
- `src/retriever.py` - Hybrid search (embeddings + BM25)
- `src/chunk_reader.py` - Agentic retry path
- `src/confidence.py` - Retrieval confidence check
- `data/chunks.json` - 340 chunks
- `data/embeddings.npy` - Pre-computed chunk embeddings

---

## Learnings from V1

### 1. Scope Check Prompt Matters
The scope checker was too aggressive, rejecting valid queries. Key fixes:
- Add explicit multi-topic examples as IN-SCOPE
- List specific terms (escrow, PMI, LTV, APY, overdraft)
- Remove vague rules like "topics not covered in Chase content"
- Clarify "personal advice" means truly personalized, not general guidance

### 2. Don't Over-Engineer Retrieval
With 63 small documents:
- Embeddings add complexity without proportional benefit
- LLM can directly judge relevance more accurately
- Category detection already narrows search space

### 3. Chunking Creates Problems
- Important info split across chunk boundaries
- Lost document context
- Required complex reranking to compensate
- Confidence-based retry was a symptom, not a solution

### 4. Extract-Then-Generate is Sound
- Forces grounding in source text
- Creates verifiable chain: source → quote → fact → claim
- Prevents hallucination by constraining generation input

### 5. Binary Judgments > Numeric Scores
- LLM scoring (1-10) is inconsistent
- Binary (yes/no, applies/doesn't) is reliable
- Simpler to aggregate and reason about

### 6. Parallel Execution is Essential
- Independent LLM calls should always run in parallel
- ThreadPoolExecutor works well
- Keeps latency manageable despite multiple calls

---

## Critical Design Decisions

### 1. No Heuristics for Query Rewriting
Always let the LLM decide when there's conversation history:
```python
if conversation_history:
    result = rewrite_query(history, query)
```
Heuristics miss contextual cases.

### 2. Acronym Expansion Before LLM
Expand acronyms BEFORE any LLM call:
- MMA → Money Market Account
- HYSA → High-Yield Savings Account
- APR → Annual Percentage Rate

### 3. Quotes Must Be Exact Substrings
In extraction, `quote` must be verifiable as exact match in source doc. This enables automated verification.

### 4. Facts Are the Only Generation Input
Generator receives extracted facts, NOT raw documents. This constrains the LLM to only use verified information.

---

## LLM Configuration

### Together API (default)
```bash
TOGETHER_API_KEY=your_key_here
```
Uses `mistralai/Ministral-3-14B-Instruct-2512` (128K context)

### Key File
- `src/llm_client.py` - Backend abstraction (reused in v2)

---

## Running Ministral 14B Locally (Alternative to Together API)

### Hardware Requirements

| Format | VRAM | File Size |
|--------|------|-----------|
| **Q4_K_M** (4-bit) | ~8-10 GB | 8.24 GB |
| **Q5_K_M** (5-bit) | ~10-12 GB | 9.62 GB |
| **Q8_0** (8-bit) | ~15-16 GB | 14.4 GB |
| **FP8** (native) | 24 GB | ~14 GB |
| **BF16** | ~28-32 GB | 27 GB |

### Option 1: Transformers (FP8, needs 24GB VRAM)
```bash
pip install git+https://github.com/huggingface/transformers
pip install mistral-common --upgrade
```

```python
from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend

model_id = "mistralai/Ministral-3-14B-Instruct-2512"
tokenizer = MistralCommonBackend.from_pretrained(model_id)
model = Mistral3ForConditionalGeneration.from_pretrained(model_id, device_map="auto")

messages = [{"role": "user", "content": "What is a credit score?"}]
tokenized = tokenizer.apply_chat_template(messages, return_tensors="pt", return_dict=True)
tokenized["input_ids"] = tokenized["input_ids"].to("cuda")

output = model.generate(**tokenized, max_new_tokens=512)[0]
response = tokenizer.decode(output[len(tokenized["input_ids"][0]):])
```

### Option 2: vLLM (OpenAI-compatible API)
```bash
pip install vllm --upgrade

vllm serve mistralai/Ministral-3-14B-Instruct-2512 \
  --tokenizer_mode mistral --config_format mistral --load_format mistral
```

Then use OpenAI client pointing to `http://localhost:8000/v1`.

### Option 3: GGUF with llama.cpp (lowest VRAM, good for Mac M-series)
```bash
huggingface-cli download mistralai/Ministral-3-14B-Instruct-2512-GGUF \
  --include "*.gguf" --local-dir ./models

./llama-cli -m models/Ministral-3-14B-Instruct-Q4_K_M.gguf -p "Your prompt" -n 256
```

### Mac M-series (32GB+ unified memory)
- Use **Q4_K_M** or **Q5_K_M** quantization
- llama.cpp or Ollama for best Metal GPU acceleration

### References
- [Ministral-3-14B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512)
- [Ministral-3-14B-Instruct-2512-GGUF](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF)

---

## Evaluation Framework

### Philosophy
- Use **different model** (Claude Sonnet) for evaluation
- **Binary judgments only** - no numeric scales
- **One judge per criterion**

### Key Files
- `eval/hard_eval_set.json` - 130 hard queries
- `eval/run_evaluation.py` - Evaluation runner

---

## Categories
- `banking` - Savings, checking, CDs, money management
- `credit-cards` - Credit scores, rewards, building credit
- `mortgage` - Home buying, refinancing, loan types
- `auto` - Car loans, financing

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

### 3. Null vs Missing in Dict
`dict.get("key", default)` returns value even if None. Use:
```python
value = d.get("key") or default
```

### 4. LLM Returns Wrong Types
Ministral sometimes returns unexpected types:
- `fact_index` as list `[0, 1]` instead of int → use `isinstance()` check
- `gaps` as list of dicts `[{"gap": "..."}]` instead of string → normalize
```python
if isinstance(fact_idx, list):
    fact_idx = fact_idx[0] if fact_idx else 0
```

### 5. Limit Facts for Generation
Too many facts (35+) causes response truncation. Limit to 15 facts max and ask for concise response (3-5 claims, not one per fact).

### 6. Document Selection Needs Query-Relevant Excerpts
First 300 chars of a doc may not contain query-relevant terms. Extract and include sentences matching query terms:
```python
def extract_query_relevant_excerpt(query: str, text: str) -> str:
    # Find sentences containing query terms
    # Include in selection prompt alongside intro
```

---

## LLM-Based Caching (ON HOLD)

### Concept
Use LLM to match semantically equivalent queries instead of exact match or embedding similarity.
- "What credit score for mortgage?" ≈ "Minimum score to buy a house?"
- LLM understands paraphrases better than embeddings

### Prototype Status
- Basic implementation in `src/v2/cache.py`
- UI toggle added in `templates/index.html`
- Tested: 8x speedup on cache hits (2.3s vs 18.7s)

### Design Decisions (Pending)

**1. Purging Strategy**
Options discussed:
- TTL (time-based expiry)
- LRU (least recently used)
- Size-based (keep last N)
- Hybrid

**2. Category Partitioning**
Options discussed:
- Partition by category (banking.json, mortgage.json, etc.)
- Single cache with category tags (recommended)

**3. Multi-Category Query Lookup**
Challenge: Cache lookup runs in parallel with pipeline, so categories unknown at lookup time.
Recommendation: Single cache, entries tagged with categories. Use categories for purging/invalidation, not lookup.

### Files
- `src/v2/cache.py` - LLM cache lookup, add/load functions
- `data/query_cache.json` - Cache storage (created at runtime)

### Resume Points
1. Decide TTL duration
2. Decide max cache size (per category or global)
3. Implement category tagging on cache entries
4. Add invalidation when documents update
