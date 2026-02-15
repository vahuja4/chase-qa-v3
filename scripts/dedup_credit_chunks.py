"""
Deduplicate near-identical credit score document chunks.

doc_031 through doc_037 are templated articles for scores 500-590 with
~90% identical text. This script:
1. Keeps doc_030 (300-600 range overview) as-is — it's genuinely different
2. Merges doc_031-037 into a single consolidated chunk that captures ALL
   unique info across the 7 docs, tagged to a virtual "doc_credit_scores"
3. Keeps original per-doc chunks but replaces their text with short
   score-specific stubs pointing to the unique content

Strategy: Extract what's UNIQUE per doc, merge into one rich chunk,
and create slim per-doc chunks with only the score-specific info.
"""
import json
import sys

sys.path.insert(0, "src")

# Load current chunks
with open("data/v3_chunks.json") as f:
    chunks = json.load(f)

DEDUP_DOCS = {"doc_031", "doc_032", "doc_033", "doc_034", "doc_035", "doc_036", "doc_037"}

# Separate target chunks from the rest
other_chunks = [c for c in chunks if c["doc_id"] not in DEDUP_DOCS]
dedup_chunks = [c for c in chunks if c["doc_id"] in DEDUP_DOCS]

print(f"Total chunks: {len(chunks)}")
print(f"Chunks to dedup: {len(dedup_chunks)} (from {len(DEDUP_DOCS)} docs)")
print(f"Other chunks: {len(other_chunks)}")

# Show what we're replacing
for doc_id in sorted(DEDUP_DOCS):
    dc = [c for c in dedup_chunks if c["doc_id"] == doc_id]
    print(f"  {doc_id}: {len(dc)} chunks, {sum(len(c['text']) for c in dc)} chars")

# Build one consolidated chunk per doc with ONLY unique/score-specific content.
# The shared advice (pay on time, reduce utilization, monitor credit) is in doc_030.
# Each doc keeps a slim chunk with: score classification + unique life impacts.

unique_content = {
    "doc_031": {
        "score": "500",
        "classification": "poor/subprime by FICO and VantageScore",
        "unique_text": (
            "A 500 credit score is classified as poor or subprime by most scoring models. "
            "With a 500 credit score, you're unlikely to qualify for most unsecured credit cards or traditional loans. "
            "If approved, you'll likely face higher interest rates and stricter terms. "
            "A 500 score can affect your ability to rent an apartment or land certain jobs. "
            "Insurance companies may charge higher premiums. "
            "Government-backed loans, like FHA mortgages, may have lower credit requirements, but approval isn't guaranteed. "
            "A 500 credit score is not the end of your financial journey — it's a starting point for improvement."
        ),
    },
    "doc_032": {
        "score": "520",
        "classification": "poor (FICO) / subprime (VantageScore)",
        "unique_text": (
            "A 520 credit score may result from late payments, collections, bankruptcy, or having very little credit history. "
            "With a 520 score, you are less likely to qualify for loans or credit cards. "
            "A 520 score can affect your ability to rent an apartment, get a cell phone or insurance, or secure certain jobs. "
            "Credit score improvements can take several months to a few years of consistent effort."
        ),
    },
    "doc_033": {
        "score": "570",
        "classification": "lower scoring category for both FICO and VantageScore (just below fair at 580)",
        "unique_text": (
            "A 570 credit score is just below the 'fair' threshold (580-669 in FICO). "
            "Creditors may view those with a 570 score as a higher risk candidate, leading to less favorable terms. "
            "Some lenders offer products specifically designed for individuals with lower credit scores. "
            "A 570 credit score can be your starting point for improvement."
        ),
    },
    "doc_034": {
        "score": "580",
        "classification": "fair (FICO) / subprime (VantageScore)",
        "unique_text": (
            "A 580 credit score is considered fair by FICO and subprime by VantageScore. "
            "Approval chances depend on: the type of credit product, credit utilization ratio, debt-to-income ratio, and payment history. "
            "Some lenders specialize in offering credit products to people with lower credit scores. "
            "Improvement is possible with dedication and consistency: pay bills on time, reduce credit utilization, "
            "regularly monitor your credit report, avoid opening too many new accounts, consider a secured credit card, "
            "and diversify your credit mix."
        ),
    },
    "doc_035": {
        "score": "582",
        "classification": "fair (FICO) / subprime (VantageScore)",
        "unique_text": (
            "A 582 credit score is similar to 580 in terms of lender perception. "
            "You may be able to improve approval chances by offering collateral or adding a co-signer. "
            "Alternative lenders may offer more flexible terms than traditional banks. "
            "A 582 credit score isn't permanent, and there are steps you can take to improve."
        ),
    },
    "doc_036": {
        "score": "585",
        "classification": "fair (FICO) / subprime (VantageScore)",
        "unique_text": (
            "A 585 credit score is considered fair by FICO and subprime by VantageScore. "
            "When trying to qualify for a mortgage with a 585 score, you may need a larger down payment, "
            "face higher interest rates, or have stricter loan terms compared to borrowers with higher scores. "
            "Insurance companies and landlords may also factor in your credit score. "
            "To help increase approval chances, try applying for credit cards or loans made for people with lower scores."
        ),
    },
    "doc_037": {
        "score": "590",
        "classification": "poor/subprime (near the fair boundary at 600)",
        "unique_text": (
            "A 590 credit score is near the boundary of the 'poor' range. "
            "Buying a home with a 590 credit score may be possible, but it may be more challenging — "
            "expect higher interest rates, larger down payments, and stricter loan terms. "
            "Buying a car may also be possible, but different dealerships and lenders may use different credit scoring models. "
            "It is usually beneficial to add a co-signer to the loan to improve approval chances and potentially lower interest rates."
        ),
    },
}

# Build new slim chunks
new_chunks = list(other_chunks)  # start with all non-dedup chunks

for doc_id in sorted(DEDUP_DOCS):
    info = unique_content[doc_id]
    old_chunks = [c for c in dedup_chunks if c["doc_id"] == doc_id]
    old_cat = old_chunks[0]["category"]
    old_title = old_chunks[0].get("title", f"{info['score']} credit score guide")

    # One slim chunk per doc with only unique content
    new_chunk = {
        "doc_id": doc_id,
        "chunk_index": 0,
        "title": old_title,
        "category": old_cat,
        "contextual_header": (
            f"This document covers the {info['score']} credit score specifically. "
            f"Score classification: {info['classification']}. "
            f"For general credit score improvement tips (pay on time, reduce utilization, monitor credit, "
            f"understand FICO vs VantageScore), see the '300 to 600: Poor credit score' document (doc_030)."
        ),
        "text": info["unique_text"],
    }
    new_chunks.append(new_chunk)

# Sort by doc_id and chunk_index for consistency
new_chunks.sort(key=lambda c: (c["doc_id"], c["chunk_index"]))

print(f"\nNew total chunks: {len(new_chunks)} (was {len(chunks)}, removed {len(chunks) - len(new_chunks)})")

# Stats on what changed
old_dedup_chars = sum(len(c["text"]) for c in dedup_chunks)
new_dedup_chars = sum(len(c["text"]) for c in new_chunks if c["doc_id"] in DEDUP_DOCS)
print(f"Dedup docs text: {old_dedup_chars} chars → {new_dedup_chars} chars ({100*new_dedup_chars/old_dedup_chars:.0f}%)")

# Save
with open("data/v3_chunks.json", "w") as f:
    json.dump(new_chunks, f, indent=2)
print(f"\nSaved to data/v3_chunks.json")
print("NOTE: You must rebuild embeddings with: python scripts/build_v3_embeddings.py")
