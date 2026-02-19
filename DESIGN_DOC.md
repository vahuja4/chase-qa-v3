Chase Q&A: RAG Pipeline Design Document

Overview

Chase Q&A is a retrieval-augmented generation (RAG) system that answers consumer questions about personal finance topics using Chase Bank's financial education content as the knowledge base. The system retrieves relevant documents from a curated corpus and generates grounded answers with source citations.

The core design goals are:
- Accurate retrieval across 307 documents spanning 4 financial categories
- Grounded generation that only uses information present in source documents
- Robustness against adversarial query patterns (negation, numerical reasoning, hard negatives)


Corpus

The knowledge base consists of 307 articles scraped from chase.com/personal/education, covering four categories:

Category         | Documents | Share
Auto             | 47        | 15%
Banking          | 37        | 12%
Credit Cards     | 59        | 19%
Mortgage         | 164       | 53%

Documents are split into 795 semantic chunks (avg ~2,000 chars each) with LLM-generated contextual headers that anchor each chunk to its parent document's topic. This prevents the "lost context" problem where a chunk about "minimum down payment" loses its association with "FHA loans" after splitting.

Chunk deduplication was applied to 7 templated credit score articles (scores 500-590) that shared ~90% identical text. These were reduced from 15 chunks to 7 slim chunks containing only score-specific unique content, with cross-references to the shared advice document. This improved retrieval precision for credit score queries.


Pipeline Architecture

The V3 pipeline processes a query through four stages:

Stage 1: Query Understanding (3 parallel LLM calls)

Three independent tasks run simultaneously:
- Scope Check: Determines if the query is answerable from the corpus. Returns in_scope, out_of_scope, or vague with a reason.
- Query Decomposition: For multi-hop queries ("How does my credit score affect getting a car loan AND a mortgage?"), splits into sub-queries that can each be answered by a single document.
- Vague Detection: Identifies queries that are too ambiguous to answer meaningfully and suggests clarifying follow-ups.

All three run in parallel so this stage adds only the latency of the slowest call, not the sum.

Stage 2: Retrieval (no LLM calls)

Hybrid retrieval combining two signals:
- Embedding similarity (80% weight): Google EmbeddingGemma (308M params, 768-dim) encodes the query and computes cosine similarity against pre-computed chunk embeddings.
- BM25 keyword matching (20% weight): Okapi BM25 with custom stopword removal to reduce same-category vocabulary inflation (e.g., "mortgage" appears in 164/307 docs and has near-zero discriminative power via IDF).

Scores are normalized to [0,1], fused with the 80/20 weighting, and aggregated from chunks to documents (max chunk score per doc). The top 10 documents (by chunk scores) are passed to the reranker.

For multi-hop queries, retrieval runs independently per sub-query and results are merged (max score per document across sub-queries).

Stage 3: Reranking (parallel LLM calls)

A pointwise LLM reranker (Claude Haiku) scores each candidate chunk independently on a 1-10 scale. All scoring calls run in parallel via ThreadPoolExecutor.

The scoring rubric explicitly penalizes topical-similarity-only matches:
- 9-10 (Primary): Directly and comprehensively answers the question with specific details
- 7-8 (Supporting): Contains information that meaningfully contributes
- 5-6 (Partial): Some relevant context but doesn't directly address the question
- 3-4 (Low): Same general topic but does NOT help answer the specific question
- 1-2 (Irrelevant): Different topic entirely

Documents scoring below 5 are filtered out (with a floor of 2 documents minimum). The top 6 are passed to generation.

Each scoring prompt includes the retrieval score (InsertRank technique) and, for multi-hop queries, the sub-query that originally retrieved the document, so the reranker understands why each candidate was selected.

Stage 4: Generation

The top-ranked documents are passed to the generator (Claude Haiku or Ministral 14B) which produces an answer grounded in the provided sources. The generator cites specific documents and is instructed to acknowledge when information is insufficient rather than hallucinate.


Evaluation Framework

The evaluation framework has three tiers: a curated dev/test set, a large expanded set, and targeted adversarial probes.

Tier 1: Dev/Test Sets (76 queries)

Hand-curated queries with golden source documents and golden answers:
- Dev set: 52 queries (39 in-scope, 13 out-of-scope)
- Test set: 24 queries (19 in-scope, 5 out-of-scope)

These cover the original 63 documents and are used for rapid iteration.

Tier 2: Expanded Eval Set (in progress, targeting ~250 queries)

The expanded eval set is being generated via a multi-stage LLM pipeline designed to produce realistic, diverse queries with verifiably grounded golden answers. Three key design problems drive the approach:

1. Coverage: The original dev/test sets only cover 63 of 307 documents. We need queries for the remaining 244 documents without hand-writing hundreds of questions.
2. Vocabulary diversity: Naive LLM-generated queries tend to parrot the source document's title. "Can you lease a used car?" is not a realistic query — a real user would ask "do dealerships do leases on pre-owned vehicles or only new ones?"
3. Golden answer integrity: Golden answers must be strictly grounded in source documents, with no external knowledge leaking in.

The core insight is a two-stage prompting strategy: Pass 1 generates queries with the golden_answer field explicitly set to "DO NOT WRITE YET" — the LLM sees the source documents to write good queries, but is forbidden from writing answers. Pass 2 then feeds ONLY the cited source document(s) to a fresh LLM call that writes the golden answer. This separation prevents knowledge contamination — if the LLM saw the full corpus while writing answers, it could incorporate information from non-cited documents, making golden answers unverifiable.

The two passes:

Pass 1 — Query Generation:

Documents are organized into 6 category-based sets:

Set | Category          | Documents
1   | Auto              | 47
2   | Banking           | 37
3   | Credit Cards      | 59
4   | Mortgage (buying) | ~62
5   | Mortgage (finance)| ~57
6   | Mortgage (other)  | ~45

Each set is sub-batched into groups of ~10 documents. This is critical — early experiments with larger batches (30-60 docs) caused the LLM to cluster queries on a subset of documents and lose track of vocabulary constraints. With 10-doc batches, the LLM maintains focus and produces ~1 query per 2 docs.

For each sub-batch, the prompt includes:
- The full text of each document (so the LLM knows what's actually in the corpus)
- A vocabulary diversity rule: "No more than 1-2 content words from the source document's title should appear in the query"
- Transformation examples showing how to convert technical terms to everyday language:
  - "auto loan delinquency" → "missed my car payments"
  - "escrow waiver" → "skipping the escrow account"
  - "mortgage preapproval" → "getting approved before i start looking"
  - "negative equity" → "owe more than the car is worth"
- A quality checklist the LLM must verify before outputting

Each generated query includes structured metadata: source document ID(s), expected status (in_scope/out_of_scope/vague), difficulty level, and category.

Out-of-scope and vague queries are generated in a separate dedicated call per category. This avoids cognitive overload — asking an LLM to simultaneously produce realistic in-scope queries, tricky out-of-scope queries, and ambiguous vague queries in one prompt degrades quality across all three. The OOS/vague prompt receives the document list as context so it can generate plausible bait queries that use domain keywords but fall outside the corpus's actual coverage.

Pass 2 — Golden Answer Grounding:

For each in-scope query, a separate LLM call receives ONLY the cited source document(s) — not the full corpus. The LLM writes a golden answer strictly grounded in the provided text. This two-pass separation is essential: if the LLM sees the full corpus during answer generation, it may incorporate information from documents other than the cited source, making the golden answer unverifiable.

The golden answer serves two purposes:
- Direct comparison target for answer quality evaluation
- Input to automatic rubric generation (criteria like factual accuracy, completeness, and specificity are derived from the golden answer's content)

Multi-hop Query Generation:

Multi-hop queries require information from 2-3 documents to answer fully (e.g., "How does my credit card debt affect getting a mortgage?" needs both a credit-cards doc about DTI impact and a mortgage doc about qualification thresholds).

The process has two stages:

1. Pair discovery: An LLM receives document titles from two categories (e.g., auto + mortgage) and identifies natural pairs where a realistic user question would need both documents. This runs across 8 category combinations (6 cross-category + 2 within-category for mortgage and auto sub-topics), producing candidate pairs that are deduplicated against a manually curated seed set.

2. Query generation: For each pair, the LLM receives both full documents and generates a query that genuinely requires information from both. The same vocabulary diversity rules apply. Pairs are batched into groups of ~15 for generation.

Target composition:

Type                  | Target Count | Source
Single-doc in-scope   | ~150         | ~33 sub-batches across 6 category sets
Multi-hop in-scope    | ~45          | Document pairs (seed + discovered)
Out-of-scope          | ~30          | Category-specific OOS calls
Vague                 | ~15          | Category-specific vague calls
Total                 | ~240         |

Tier 3: Adversarial Eval (in progress, targeting ~70 queries)

Targeted probes designed to expose specific retrieval and reranking failure modes, informed by academic research on embedding model weaknesses.

Strategy 1 — Doc-Aware Rewrites (targeting ~50 queries):
Existing in-scope queries are rewritten to target three failure modes while preserving the same golden source document:
- Negation: Flip the intent using negation. "What helps my credit score" becomes "What things will NOT actually help my credit score." Embeddings encode topic but ignore logical operators — "not X" has >0.95 cosine similarity with "X."
- Numerical reasoning: Introduce specific numbers that require threshold comparison. "What credit score do I need?" becomes "I got a 615 score, can I get approved or am I still too low?" Embedding models achieve ~52% accuracy on financial numerical content (barely above random).
- Inference: Require logical deduction from document premises. "What are the PMI requirements?" becomes "If I put 25% down, do I still need PMI?" — requires inferring 25% > 20% threshold.

Candidate selection uses heuristics: negation candidates have docs containing "not"/"avoid"/"required"; numerical candidates have docs with 2+ numbers; inference candidates have docs >1,500 chars (more room for multi-fact reasoning chains).

Strategy 2 — Doc-Pair Hard Negatives (targeting ~20 queries):
Exploits high-similarity document pairs discovered via embedding cosine similarity:
1. Average chunk embeddings per document to get document-level vectors
2. Compute pairwise cosine similarity across all 307 documents
3. Filter to the 0.6-0.98 similarity range (below 0.6 is too dissimilar, above 0.98 is near-duplicate)
4. For each pair, generate a query that should retrieve doc_a but embeddings would confuse with doc_b

Three sub-modes:
- Hard negative: Same-category docs with high vocabulary overlap answering different specific questions
- Entity confusion: Similar financial products (e.g., ARM adjustment frequency — two docs with cosine sim 0.949)
- Keyword bait: Cross-category docs sharing misleading keywords


Evaluation Metrics

Retrieval is measured at two stages:
- Pool Recall: % of golden documents that appear anywhere in the candidate set before reranking (measures retrieval quality)
- Final Recall (@6): % of golden documents that survive reranking into the top 6 (measures reranker quality)
- MRR (Mean Reciprocal Rank): Average of 1/rank for the first correct document

Answer quality is measured via rubric-based grading:
- An LLM judge (Claude Haiku) grades each generated answer against the golden answer on per-criterion rubrics
- Rubrics are auto-generated from golden answers, with criteria like factual accuracy, completeness, and specificity


Preliminary Results (from a sample of ~60 adversarial queries)

While the full eval set is still being generated, we ran retrieval evaluation on an early sample of ~60 adversarial queries (a mix of rewrites and hard negatives) to validate the pipeline and identify failure modes early. The eval runner supports two reranking strategies: "chunk" (reranks individual chunks independently) and "doc" (groups all chunks by parent document). The chunk strategy consistently outperforms doc, so results below use chunk-level reranking.

Adversarial Rewrites (sample of 26 queries — negation and numerical modes):

Mode        | Queries | Pool Recall | Final Recall | Notes
Negation    | 14      | 100%        | 100%         | Reranker handles negation well
Numerical   | 12      | 92%         | 75%          | Reranker can't do threshold comparisons
Overall     | 26      | 96%         | 88%          |

Hard Negatives (sample of 21 queries):

Mode             | Queries | Pool Recall | Final Recall | Notes
Entity confusion | 7       | 100%        | 100%         | Resolved after truncation fix
Hard negative    | 13      | 92%         | 77%          | 3 failures from near-duplicate doc pairs
Keyword bait     | 1       | 100%        | 0%           | Cross-category keyword overlap
Overall          | 21      | 95%         | 81%          |


Key Findings

1. Pool recall is high (95-96%) across all adversarial queries. The embedding + BM25 retrieval consistently surfaces the correct document into the candidate pool. The bottleneck is the reranker's ability to discriminate between the correct document and topically similar distractors.

2. Chunk-level reranking outperforms document-level. The chunk strategy sends the top 25 individual chunks by retrieval score to the reranker. The doc strategy sends all chunks for the top 10 documents (~27 chunks total), overwhelming the reranker with low-relevance padding from the same document. In early testing, this gap was as large as 84% vs. 54% final recall.

3. Negation queries are handled well (100% final recall). Despite embeddings being theoretically blind to negation, the LLM reranker compensates by understanding the query's intent when scoring documents.

4. Numerical reasoning is the primary weakness. The reranker cannot perform threshold comparisons ("85% > 80% optimal range, so don't charge") or transfer calculations to different numbers ("18% APR on $2,500" when the doc uses "20% on $100"). This is consistent with academic findings that embedding models achieve ~52% accuracy on financial numerical content.

5. Hard negative discrimination remains challenging for near-duplicate documents. When two documents share >0.85 cosine similarity and discuss the same sub-topic (e.g., two docs about credit scores 580 vs 585), the pointwise reranker cannot reliably distinguish them. However, entity confusion across genuinely different products (e.g., ARM types, insurance requirements) was fully resolved after removing document truncation.

6. Removing document truncation improved results significantly. The reranker previously truncated documents to 1,500 characters (a leftover from an earlier cross-encoder with a 512-token context window). Since 99% of chunks exceed 1,500 chars, the reranker was seeing only 42-64% of each document. Removing this limit improved hard negative final recall from 52% to 81% and resolved all entity confusion failures.


Architecture Diagram

Query
  |
  v
[Scope Check] ──parallel── [Decomposer] ──parallel── [Vague Check]
  |                              |                          |
  v                              v                          v
  in_scope?                 sub-queries                 is_vague?
  |                              |
  v                              v
[Embedding + BM25 Retrieval] ── per sub-query, merge candidates
  |
  v
  Top 10 docs (25 chunks)
  |
  v
[LLM Pointwise Reranker] ── parallel scoring, top 6
  |
  v
[Generator] ── grounded answer with citations


Technology Stack

- Embedding model: Google EmbeddingGemma (308M params, 768-dim, CPU inference)
- BM25: rank-bm25 with custom financial stopword list
- Reranker: Claude Haiku (pointwise parallel scoring)
- Generator: Claude Haiku or Ministral 14B (via Together API)
- Eval judge: Claude Haiku (rubric-based grading)
- Backend: Flask (Python)
- Preprocessing: One-time chunk generation + embedding computation


Repository Structure

src/v3/
  pipeline.py        # Main orchestration
  retriever.py       # Hybrid embedding + BM25 retrieval
  llm_reranker.py    # Pointwise parallel LLM reranker
  generator.py       # Answer generation
  decomposer.py      # Multi-hop query decomposition
  embeddings.py      # EmbeddingGemma utilities

eval/
  run_retrieval_eval.py        # Retrieval + reranking evaluation
  run_rubric_eval.py           # Answer quality evaluation
  generate_expanded_eval.py    # Eval set generation pipeline
  expanded/                    # Generated eval data (per-set + adversarial)

data/
  documents.json       # 307 full documents
  v3_chunks.json       # 795 semantic chunks with contextual headers
  v3_embeddings.npz    # Pre-computed chunk embeddings
