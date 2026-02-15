"""Test queries designed to differentiate embedding models.

These queries target information that only appears beyond token 256 in chunks,
meaning MiniLM (256 limit) and MPNet (384 limit) embed truncated versions
while EmbeddingGemma (2048 limit) embeds the full content.
"""
import json
import sys
sys.path.insert(0, "src")

import v3.embeddings as emb
from v3.embeddings import encode_query, load_embeddings, cosine_similarity, embeddings_path_for
from v3.retriever import _load_chunks, _get_bm25, _tokenize
import numpy as np

QUERIES = [
    {
        "query": "do i need power of attorney to manage my moms finances",
        "target_doc": "doc_021",
        "why": "POA/conservatorship/guardianship only appear after token 256 in chunk2",
    },
    {
        "query": "how do i protect my elderly parents from bank scams",
        "target_doc": "doc_021",
        "why": "'scam', 'unsolicited', 'verify', 'beneficiary' only in hidden portion of chunk1",
    },
    {
        "query": "does chase credit journey use fico or vantagescore",
        "target_doc": "doc_047",
        "why": "'vantagescore', '7 days', 'refresh' only in hidden portion of chunk0",
    },
    {
        "query": "what is agricultural zoning and how does it protect farmland",
        "target_doc": "doc_062",
        "why": "'agricultural', 'farmland', 'historic' only in hidden portion of chunk1",
    },
    {
        "query": "what happens if you violate zoning laws",
        "target_doc": "doc_062",
        "why": "'violat', 'fine', 'cease-and-desist', 'penalty' only in hidden portion of chunk2",
    },
    {
        "query": "can you close on a house remotely without being there in person",
        "target_doc": "doc_054",
        "why": "'eclosing', 'notary', 'video', 'wire transfer' only in hidden portion of chunk2",
    },
]


def run_retrieval_comparison():
    models = ["embeddinggemma", "mpnet", "minilm"]
    chunks = _load_chunks()
    bm25 = _get_bm25(chunks)

    for q in QUERIES:
        print(f"\n{'='*80}")
        print(f"Query: \"{q['query']}\"")
        print(f"Target: {q['target_doc']} — {q['why']}")
        print(f"{'='*80}")

        for model_key in models:
            emb_data = load_embeddings(embeddings_path_for(model_key))
            embeddings_matrix = emb_data["embeddings"]
            chunk_doc_ids = emb_data["doc_ids"]

            # Set model for encoding
            emb.EMBEDDING_MODEL = model_key
            query_vec = encode_query(q["query"], model_key=model_key)
            emb_scores = cosine_similarity(query_vec, embeddings_matrix)

            # BM25 (same for all models)
            bm25_scores = bm25.get_scores(_tokenize(q["query"]))

            # Normalize
            emb_min, emb_max = emb_scores.min(), emb_scores.max()
            if emb_max > emb_min:
                norm_emb = (emb_scores - emb_min) / (emb_max - emb_min)
            else:
                norm_emb = np.zeros_like(emb_scores)

            bm25_max = bm25_scores.max()
            norm_bm25 = bm25_scores / bm25_max if bm25_max > 0 else np.zeros_like(bm25_scores)

            combined = 0.8 * norm_emb + 0.2 * norm_bm25

            # Aggregate to doc level (max chunk score per doc)
            doc_scores = {}
            doc_best_chunk = {}
            for idx in range(len(chunks)):
                doc_id = chunk_doc_ids[idx]
                score = float(combined[idx])
                raw_emb = float(emb_scores[idx])
                if doc_id not in doc_scores or score > doc_scores[doc_id]:
                    doc_scores[doc_id] = score
                    doc_best_chunk[doc_id] = {
                        "chunk_idx": chunks[idx]["chunk_index"],
                        "emb_raw": raw_emb,
                        "emb_norm": float(norm_emb[idx]),
                        "bm25_norm": float(norm_bm25[idx]),
                        "combined": score,
                    }

            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

            # Find target doc rank
            target_rank = next((i+1 for i, (did, _) in enumerate(sorted_docs) if did == q["target_doc"]), None)

            print(f"\n  {model_key:15s} | target_doc rank: {target_rank}/63")
            for i, (doc_id, score) in enumerate(sorted_docs[:10]):
                info = doc_best_chunk[doc_id]
                marker = " <<<" if doc_id == q["target_doc"] else ""
                print(f"    #{i+1:2d} {doc_id:8s} combined={score:.4f} (emb={info['emb_norm']:.3f} bm25={info['bm25_norm']:.3f} raw_emb={info['emb_raw']:.4f}) chunk{info['chunk_idx']}{marker}")


if __name__ == "__main__":
    run_retrieval_comparison()
