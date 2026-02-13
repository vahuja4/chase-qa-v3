# Error Patterns Across Pipelines

Observed from running golden eval queries against V2, Graph-RAG, and V3 pipelines.
All pipelines use Ministral 14B via Together API.

---

## Query 1: `whats PMI and how do i get rid of it`
**Golden source: doc_056 | Expected: definition + process with specific facts**

### Retrieval Errors

| Pattern | Pipeline | Detail |
|---------|----------|--------|
| Noisy retrieval | V3 | Retrieved doc_051 (mortgage note), doc_048 (20-yr mortgage), doc_053 (name changes) — none relevant to PMI |
| Noisy retrieval | Graph-RAG | Retrieved doc_052 (closing timeline), doc_048, doc_051 — tangentially related at best |
| Lean but imprecise | V2 | Only 3 docs, but doc_059 (amortization) is irrelevant to PMI |
| All pipelines | All | All retrieved doc_059 (amortization) — likely because PMI is part of monthly payments and amortization discusses payments. False semantic overlap |

### Generation Errors

| Pattern | Pipeline | Detail |
|---------|----------|--------|
| Missing actionable details | V2, Graph-RAG | Neither extracted Chase phone number (1-800-848-9136) or mailing address — critical for a "how do I get rid of it" question |
| Fact→inference demotion | V2 | LTV 80% threshold is stated explicitly in doc_056 but V2 demoted it to an inference ("this suggests you'll need to meet LTV thresholds") |
| Gaps as structured object | V3 | Returned gaps as a dict `{specific_loan_type_requirements: ..., investor_requirements: ...}` instead of string — generator schema drift |
| Over-hedging | V2 | "While not explicitly stated, this suggests..." for the LTV threshold that IS explicitly stated in the document |

### Extraction Errors (V2/Graph-RAG only)

| Pattern | Pipeline | Detail |
|---------|----------|--------|
| Contact info dropped | V2, Graph-RAG | Fact extraction step filtered out the phone number and mailing address — treats them as non-factual despite being critical to the user's question |
| Fact count inflation | Graph-RAG | 14 facts extracted, many from irrelevant docs (closing timeline, amortization) — dilutes signal for generation |

---

## Query 2: `buying car before house bad idea?`
**Golden source: doc_002 | Expected: nuanced analysis with 43% DTI, 3 impact factors, exceptions**

### Retrieval Errors

| Pattern | Pipeline | Detail |
|---------|----------|--------|
| Category misroute | V2, Graph-RAG | Detected categories as `[auto, banking]` instead of `[auto, mortgage]`. doc_002 is categorized as "auto" so it was still found, but mortgage-related context was missed |
| Over-retrieval | V2 | 9 docs selected — included budgeting, bill management, cash management, rental cars. Only 2-3 are relevant |
| Semantic noise | V3 | Retrieved car broker (doc_014), pre-purchase inspection (doc_010) — "buying car" keyword match but wrong intent |
| Graph noise | Graph-RAG | Retrieved doc_053 (add/remove name on mortgage) — entity "mortgage" matched but irrelevant to car-before-house decision |

### Generation Errors

| Pattern | Pipeline | Detail |
|---------|----------|--------|
| Missing exception cases | All | None mentioned that buying a car first is OK if: (a) paying cash, (b) DTI remains low, (c) mortgage is far off. These are explicit in doc_002 |
| Missing key comparison | All | Doc_002 states "mortgages are more sensitive to credit fluctuations than auto loans" — none of the pipelines surfaced this |
| Noise contamination | V2 | 8 claims include irrelevant ones from non-target docs: "prioritizing essential bills over car payments", "co-signer needed for first-time car loan" — true facts but wrong context |
| Fact count explosion | V2 | 28 facts extracted from 7 docs — well above the 15-fact recommended limit. Generator had to work with noisy input |
| Inference overreach | V3 | Inferred "delay purchase until after mortgage" — reasonable advice but not stated in any document. Crosses from inference into unsupported recommendation |

---

## Recurring Error Patterns

### 1. NOISY RETRIEVAL
**All pipelines retrieve too many irrelevant documents.**
- V2 selects 9 docs when 1-2 would suffice (over-retrieval)
- V3/Graph-RAG retrieve 6 by default even when 1-2 are needed
- Semantic similarity pulls in docs with surface-level keyword overlap (e.g., "amortization" for PMI, "car broker" for car-before-house)

**Impact**: Irrelevant docs add noise to extraction/generation, producing diluted or off-topic claims.

**Potential fix**: Dynamic top-k based on score distribution (gap between top doc and rest), or a relevance threshold cutoff.

### 2. FACT EXTRACTION DROPS ACTIONABLE DETAILS (V2/Graph-RAG)
**The extraction step filters out contact info, addresses, and procedural details.**
- Phone numbers, mailing addresses, specific dates treated as non-facts
- The extractor prompt focuses on "facts with quotes" — operational details don't fit this frame

**Impact**: V3 (which skips extraction and passes full docs to generator) consistently captures these details. V2/Graph-RAG lose them.

**Potential fix**: Broaden extraction prompt to include "actionable information" (contact details, steps, deadlines) alongside factual claims.

### 3. EXPLICIT FACTS DEMOTED TO INFERENCES
**Pipelines sometimes classify directly-stated facts as inferences.**
- V2 treated "LTV 80% threshold" as an inference despite being explicit in doc_056
- This appears to happen when the extractor misses the fact, so the generator can only infer it from partial context

**Impact**: Reduces answer confidence and adds unnecessary hedging ("While not explicitly stated...").

**Root cause**: Fact extraction step didn't capture the specific fact, so the generator correctly flags it as not present in its input — but it IS in the source document. The problem is upstream in extraction, not generation.

### 4. MISSING EXCEPTION/NUANCE CASES
**All pipelines miss conditional or exception information.**
- Doc_002 lists 3 scenarios where buying a car first is OK — none of the pipelines mentioned any
- The "positive case" (when it's fine to buy a car first) was consistently dropped in favor of the "risk case"

**Impact**: Answers are one-sided, missing the nuance that makes the golden answer complete.

**Potential cause**: Generator prompt emphasizes claims and citations, which biases toward definitive statements. Conditional/exception cases ("it's OK if X") may not match the claim/inference schema well.

### 5. CATEGORY DETECTION GAPS
**Scope checker sometimes routes to wrong categories for cross-domain queries.**
- "buying car before house" → detected as `[auto, banking]` by V2/Graph-RAG instead of `[auto, mortgage]`
- Still found the right doc because it's categorized as "auto", but mortgage-specific candidates were excluded

**Impact**: For queries where the target doc is in the missed category, this would be a total retrieval failure.

**Potential fix**: Cross-category queries should be more aggressively routed. "house" should always trigger mortgage category.

### 6. GAPS FIELD SCHEMA DRIFT
**The generator returns `gaps` in inconsistent formats.**
- Sometimes a string, sometimes a dict, sometimes a list
- V3 returned gaps as a nested dict with keys like `specific_loan_type_requirements`
- Golden eval expects string or null

**Impact**: Downstream consumers (UI, evaluation) must handle multiple formats or break.

**Potential fix**: Stricter schema enforcement in generator prompt, or post-processing normalization (already partially done in generator.py but not covering all cases).

---

## Pipeline-Specific Patterns

### V2
- **Strength**: Deepest extraction (quotes traceable to source)
- **Weakness**: Over-retrieval → fact explosion → noisy generation. 28 facts for a single-doc question is excessive.

### Graph-RAG
- **Strength**: Best entity understanding (identified "43% DTI threshold" as entity). Fastest when graph has good coverage.
- **Weakness**: Graph edges sometimes pull in topically-adjacent but irrelevant docs (mortgage name changes for a PMI question).

### V3
- **Strength**: Best answer completeness (captures details V2/Graph-RAG extraction misses). Fastest on warm queries.
- **Weakness**: Cold start penalty (~11s model load). Retrieval noise from embedding similarity (surface keyword matches).
