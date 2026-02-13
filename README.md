# Chase Q&A

A conversational Q&A system for Chase Bank financial education content using RAG (Retrieval-Augmented Generation). Built with three architecture iterations exploring different retrieval and generation strategies.

## Corpus

- **63 documents** across 4 categories: banking, credit cards, mortgage, auto
- Largest doc ~3,600 tokens; entire corpus ~85K tokens
- Small enough for full-document processing (no chunking needed)

## Architectures

### V2 — LLM-Based Retrieval (Current)

Full-accuracy pipeline with verifiable citations. Uses LLM calls for document selection, fact extraction with exact quotes, and per-claim verification.

```
Query Rewriting → Scope/Category → Document Selection → Fact Extraction → Generation (ARQ) → Verification
```

- **Extract-then-generate**: facts with exact quotes create a verifiable chain (source → quote → fact → claim)
- **Binary document selection**: LLM judges relevance per-doc (no embeddings, no top-k)
- **Per-claim verification**: each claim traced back to fact traced to source
- **~27-30s latency**

### V3 — Embedding Pipeline (Fast)

Speed-optimized pipeline using EmbeddingGemma + BM25 hybrid retrieval with no LLM calls for retrieval.

```
Scope/Category → Embedding + BM25 Retrieval → Generation
```

- **Hybrid retrieval**: cosine similarity + BM25, chunk-to-doc mapping
- **Semantic chunking**: 164 chunks with LLM-generated contextual headers (one-time preprocessing)
- **~3.5-5s latency**

### V1 — Chunk-Based (Legacy)

Original architecture using chunked embeddings with confidence-based retry. Kept for reference.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```bash
TOGETHER_API_KEY=your_key_here
# Optional for V3 embedding model
HF_TOKEN=your_hf_token_here
```

### One-Time Preprocessing

```bash
# V2: Generate doc metadata (summaries + questions)
python scripts/generate_doc_metadata.py

# V3: Build chunks and embeddings
python scripts/build_v3_chunks.py
python scripts/build_v3_embeddings.py
```

## Usage

### Web UI

```bash
python app.py
```

Opens a Flask chat interface with pipeline step visibility and side-by-side comparison of V2, V3, and Graph-RAG.

### CLI

```bash
python main.py
```

## Project Structure

```
src/
  v2/                  # Current LLM-based pipeline
    pipeline.py        # Orchestration
    scope.py           # Scope check + category detection
    selector.py        # Batched document selection
    extractor.py       # Fact extraction with quotes
    generator.py       # ARQ generation
    verifier.py        # Per-claim verification
  v3/                  # Fast embedding pipeline
    pipeline.py        # Orchestration
    retriever.py       # Hybrid embedding + BM25
    generator.py       # Simplified generation
    embeddings.py      # EmbeddingGemma utilities
  llm_client.py        # LLM backend abstraction
app.py                 # Flask web interface
data/
  documents.json                # Full documents
  documents_with_metadata.json  # Docs + summaries + questions
  content_graph.json            # Article relationship graph
  v3_chunks.json                # Chunked docs with contextual headers
eval/
  hard_eval_set.json   # 130 evaluation queries
  run_evaluation.py    # Evaluation runner (uses Claude Sonnet)
```

## LLM Backend

Uses **Ministral 14B** (`mistralai/Ministral-3-14B-Instruct-2512`) via [Together AI](https://together.ai) by default. See `CLAUDE.md` for local deployment options (vLLM, llama.cpp, Transformers).

## Evaluation

Binary-judgment evaluation using Claude Sonnet as judge (separate model from pipeline):

```bash
python eval/run_evaluation.py
```
