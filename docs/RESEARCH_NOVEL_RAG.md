# Novel RAG Techniques — Research Notes (Feb 2026)

Research into practical novelty additions for the Chase Q&A pipeline.
Current architecture: V3 = EmbeddingGemma + BM25 hybrid → LLM rerank (Haiku) → ARQ generation (Ministral 14B).

---

## 1. HopRAG — Passage Graph for Multi-Hop (ACL 2025)

**Paper:** https://arxiv.org/abs/2502.12442

**Problem it solves:** Our multi-hop recall is 67% (31/46). Pool recall (76%) is the ceiling —
retrieval misses bridging chunks that connect sub-queries. Pure embedding similarity can't find
chunks that are relevant only in the context of other chunks.

**How it works:**
- **Offline (index time):** For each chunk, an LLM generates "pseudo-queries" — questions this
  chunk answers, and questions whose answers would naturally lead to this chunk.
  Edges are created between chunks connected by these pseudo-queries (using hybrid retrieval
  to find matching chunks).
- **Online (query time):** After seed retrieval (embedding+BM25), traverse graph edges from
  seed chunks. Use LLM reasoning to evaluate whether neighboring chunks are relevant via
  the pseudo-query edges. Score by "Helpfulness" metric combining textual similarity and
  logical importance.

**Why it fits us:** With 156 chunks, the graph is tiny (~500-1000 edges). Building it is a
one-time offline cost. Graph traversal at query time is near-free. Directly attacks the
pool recall ceiling by expanding the candidate set through semantic edges.

**Results:** 76.78% higher answer accuracy and 65.07% improved retrieval F1 over conventional RAG.

**Implementation effort:** Medium. One-time LLM cost to generate pseudo-queries for 156 chunks,
then build adjacency list. At query time, add a graph traversal step after initial retrieval.

---

## 2. Context Compression — EXIT (ACL 2025)

**Paper:** https://arxiv.org/abs/2412.12559
**Code:** https://github.com/ThisIsHwang/EXIT

**Problem it solves:** Our 6 retrieved chunks contain noise — irrelevant sentences within
otherwise relevant chunks. This distracts the generator and inflates token count.

**How it works:**
1. Split retrieved chunks into sentences
2. Classify each sentence as relevant/irrelevant using a small model (~100-300M params),
   considering full document context (not just the sentence in isolation)
3. Recombine selected sentences in original order

**Key finding:** Compression *improves* QA accuracy — removing noise helps more than losing context hurts.
Reduces inference time to ~1 second for the compression step itself.

**Why it fits us:** Our 6 chunks × ~200 tokens = ~1200 tokens going to Ministral. EXIT could
compress to ~400-600 tokens. Main benefit is noise reduction (better answers), secondary benefit
is faster generation (fewer input tokens).

**Other options considered:**
- **LLMLingua-2** (ACL 2024): Token-level classification using XLM-RoBERTa. 3-6x faster than
  original LLMLingua. 95-98% accuracy retention at 2-5x compression. Code: https://github.com/microsoft/LLMLingua
- **RECOMP:** Extractive + abstractive compression. Interesting feature: if retrieved docs are
  irrelevant, outputs empty summary (implicit OOS detection). Code: https://github.com/carriex/recomp
- **PROVENCE** (Naver Labs 2025): Uses reranker scores for sentence-level pruning. Aligns with
  our architecture since we already have a reranker.

**Implementation effort:** Low-Medium. Load a small classifier, run sentence classification on
6 chunks before generation. Adds ~200-500ms but saves on generation side.

---

## 3. Corrective RAG (CRAG)

**Paper:** https://arxiv.org/abs/2401.15884
**Code:** https://github.com/HuskyInSalt/CRAG/
**LangGraph tutorial:** https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_crag/

**Problem it solves:** Standard RAG trusts retrieval blindly. If the retriever returns marginally
relevant docs, the generator hallucinates confidently. We need a quality gate between retrieval
and generation.

**How it works:**
- After retrieval, a lightweight evaluator grades each document: Correct / Ambiguous / Incorrect
- **Correct (high confidence):** Refine documents (extract key facts, filter noise), generate
- **Incorrect (low confidence):** Discard retrieval, trigger fallback (clarification question,
  or hedge the answer)
- **Ambiguous:** Combine filtered retrieval with fallback strategy

**Why it fits us:** We already have pieces of this — vague detection before retrieval, and
low-confidence clarification after Granite reranking. CRAG extends it to *after* retrieval
with a more principled grading system. Could use the Haiku reranker's output distribution
as a quality signal — if most docs rank low, retrieval quality is poor.

**Implementation effort:** Medium. The evaluator can be a prompted LLM call or derived from
existing reranker scores. The routing logic is straightforward.

---

## 4. Bayesian BM25 (bb25)

**Repo:** https://github.com/instructkr/bb25
**Paper:** https://www.researchgate.net/publication/400212695

**Problem it solves:** Our hybrid fusion uses hand-tuned weights (0.8 embedding / 0.2 BM25).
BM25 scores are unbounded and don't represent probabilities, causing scale mismatch with
cosine similarity. Shared vocabulary inflates BM25 scores for irrelevant same-category docs.

**How it works:**
1. **Sigmoid calibration:** Maps raw BM25 → probability via `sigmoid(α * (score - β))`
2. **Bayesian prior:** Composite prior from term frequency (0.7 weight) + doc length (0.3 weight).
   Zero query-term TF → low prior → even moderate BM25 scores get squashed.
3. **Posterior:** Bayes' rule combines likelihood and prior into true relevance probability.
4. **Hybrid fusion:** Both signals are now probabilities. Use OR fusion
   `P(rel) = 1 - (1-p_bm25)(1-p_vec)` — no arbitrary weights.

**Why it fits us:** Directly addresses our BM25 noise problem. The Bayesian prior penalizes
docs with zero query-term TF, which is exactly what causes false positives in our same-category
retrieval.

**Results:** +1% NDCG on SQuAD (English) over standard BM25+Dense weighted sum.

**Concerns:** Small corpus (156 chunks) may not provide enough data for priors to calibrate well.
The α/β params need tuning. Adding a dependency for potentially marginal improvement on an
already-fast step (~150ms).

**Implementation effort:** Low. `pip install bb25`, swap in the scorer. But needs α/β tuning
on our eval set.

---

## 5. Generate-then-Verify with Haiku

**Problem it solves:** Our current pipeline either does full claim verification (slow, often
skipped) or no verification at all. We need a lightweight quality gate.

**How it works:**
- After Ministral generates the answer, one Haiku call: "Is this answer fully supported by
  the provided context? List any claims not grounded in the documents."
- If Haiku says YES: return answer with high confidence
- If Haiku flags issues: return answer with caveat, or re-generate with stricter grounding

**Why it fits us:** We already pay for Haiku in reranking. One more ~1-2s call gives us a
quality gate without the full claim-by-claim verification overhead. This is a lightweight
version of Self-RAG without fine-tuning.

**Implementation effort:** Low. Single LLM call, simple prompt, binary routing.

---

## 6. Adaptive Pipeline Depth

**Paper:** https://arxiv.org/abs/2403.14403 (Adaptive-RAG, NAACL 2024)
**LangGraph:** https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_adaptive_rag/

**Problem it solves:** All queries go through the same pipeline regardless of complexity.
"What is APR?" doesn't need decomposition + LLM reranking + ARQ generation.

**How it works:**
- Train a lightweight classifier or use heuristics to predict query complexity
- Route: SIMPLE (skip decomposition + rerank) / MODERATE (skip rerank) / COMPLEX (full pipeline)
- Potential ~3s savings on simple queries (skip reranker)

**Open question:** Query decomposition alone is NOT a reliable complexity signal. A single
sub-query doesn't mean "simple" — "What happens if I can't pay my mortgage?" is single-hop
but needs careful retrieval. A proper classifier would need more features:
- Number of entities in the query
- Presence of comparative/causal language
- Whether scope check flagged multiple categories
- Historical accuracy on similar query types

**Implementation effort:** Medium-Hard if doing it properly with a trained classifier.
Easy if using simple heuristics (but those may not be reliable).

---

## 7. HopRAG Alternative: LinearRAG (ICLR 2026)

**Paper:** https://arxiv.org/abs/2510.10114
**Code:** https://github.com/DEEP-PolyU/LinearRAG

**Problem it solves:** Same as HopRAG — multi-hop retrieval — but without the expensive
LLM-based relation extraction that traditional GraphRAG requires.

**How it works:**
- Builds a "Tri-Graph" using only lightweight entity extraction and semantic linking
- No LLM calls for graph construction — zero extra token consumption
- Retrieval: (1) relevant entity activation via local semantic bridging,
  (2) passage retrieval through global importance aggregation

**Why it fits us:** Graph construction scales linearly, cheap for 156 chunks. Could complement
or replace our existing Graph-RAG pipeline (which uses a manually built entity graph).

**Implementation effort:** Medium.

---

## 8. Speculative RAG (ICLR 2025)

**Paper:** https://arxiv.org/abs/2407.08223
**Google Research blog:** https://research.google/blog/speculative-rag-enhancing-retrieval-augmented-generation-through-drafting/

**Problem it solves:** Single-generation RAG has position bias (info in the middle of long
contexts gets ignored). Also, one bad retrieval can ruin the entire answer.

**How it works:**
1. Cluster retrieved docs into 2-3 groups by content similarity
2. Generate draft answers in parallel (one per group) using a small/fast model
3. A larger model verifies/selects the best draft in a single pass

**Results:** +12.97% accuracy, 51% latency reduction on PubHealth.

**Why it fits us:** We have 6 reranked chunks. Could cluster into 2-3 groups, generate
2-3 draft answers with Ministral in parallel, have Haiku pick the best. Same wall-clock
time, better answer quality.

**Implementation effort:** Medium. Orchestrating parallel generation + Haiku verification.

---

## 9. Confidence Estimation (Zero-Cost)

**Problem it solves:** We don't report answer confidence. Users don't know if the answer
is well-grounded or a stretch.

**Approach A — Retrieval score heuristics (zero cost):**
```python
def estimate_confidence(retrieval_scores, reranker_output):
    top_score = retrieval_scores[0]
    score_gap = retrieval_scores[0] - retrieval_scores[1]
    if top_score > 0.85 and score_gap > 0.15:
        return "HIGH"
    if top_score < 0.5:
        return "LOW"
    return "MEDIUM"
```

**Approach B — Self-consistency (2x generation cost):**
Generate answer twice with temperature > 0. If both agree on key facts, high confidence.

**Approach C — Token log-probabilities (if API exposes them):**
Average log-prob of generated tokens. Low average = model is uncertain.

**Implementation effort:** Low (approach A is free, just uses existing scores).

---

## 10. PromptPRF — Offline Structured Features

**Paper:** https://arxiv.org/abs/2503.14887

**Problem it solves:** Retrieval quality depends on how well chunk text matches queries.
Our contextual headers help, but structured features (entities, keywords, CoT terms)
could improve matching further.

**How it works:**
- At indexing time, use LLM to extract from each chunk: entity lists, keyword-CoT,
  focused summaries
- These features are query-independent and generated once offline
- At query time, augment chunk representations with these pre-computed features
- Zero additional query-time latency

**Why it fits us:** Similar to what our contextual headers already do, but more structured.
Could replace or augment the headers with explicit entity + keyword metadata.

**Implementation effort:** Low. One-time LLM cost for 156 chunks.

---

## Priority Ranking for Implementation

### Tier 1: High impact, low-medium effort
1. **Context Compression (EXIT)** — directly improves answer quality + speed
2. **Generate-then-Verify (Haiku)** — lightweight quality gate, uses existing model
3. **Confidence estimation** — zero cost, uses existing retrieval scores

### Tier 2: High impact, medium effort
4. **HopRAG passage graph** — biggest potential gain on multi-hop recall
5. **Bayesian BM25 (bb25)** — principled fusion, addresses BM25 noise
6. **CRAG retrieval grading** — quality gate between retrieval and generation

### Tier 3: Interesting, higher effort or uncertain payoff
7. **Speculative RAG** — better answers on complex queries
8. **LinearRAG** — alternative graph construction for multi-hop
9. **Adaptive pipeline depth** — needs a proper complexity classifier
10. **PromptPRF** — incremental over existing contextual headers
