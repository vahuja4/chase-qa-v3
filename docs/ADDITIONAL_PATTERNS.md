# Additional Patterns: Add These to the Pacing Layer

**Read the main IMPLEMENTATION_SPEC.md first. This file contains four additional patterns to implement after the core system is working.**

---

## Pattern 1: User Correction / Intent Mismatch

The RAG answer is technically correct but not what the user wanted. Pacing surfaces this early — the user reads the 1-2 sentence headline and says "no, that's not what I meant." We need an explicit correction path.

### Guideline (add to `guidelines/pacing.py`)

```python
await agent.create_guideline(
    condition=(
        "The customer corrects the agent, says 'that's not "
        "what I meant', 'no I was asking about', or indicates "
        "the response missed their intent"
    ),
    action=(
        "Acknowledge the misunderstanding without being defensive. "
        "Ask a clarifying question to understand what they actually "
        "need. Do NOT continue expanding from the cached answer — "
        "treat this as a signal that the cached answer may be wrong "
        "and a new retrieval may be needed."
    ),
)
```

### Journey Branch (add to `journey.py`)

Add a Correction transition from both the Headline and Expand states. After the user clarifies, re-run the full rewrite → retrieve → headline cycle with the corrected intent.

```python
# From Headline: user says "no, that's not what I meant"
t_correct_from_headline = await t3.target.transition_to(
    chat_state=(
        "Acknowledge the misunderstanding and ask a "
        "clarifying question"
    ),
    condition=(
        "The customer indicates the response missed "
        "their intent or corrects the agent"
    ),
)

# After clarification, re-run the full pipeline
t_correct_rewrite = await t_correct_from_headline.target.transition_to(
    tool_state=rewrite_query,
)
t_correct_retrieve = await t_correct_rewrite.target.transition_to(
    tool_state=retrieve_and_generate,
)

# Merge back into headline delivery with the new answer
await t_correct_retrieve.target.transition_to(
    state=t3.target,  # back to the Headline state
)

# Same correction path from Expand state
await t4a.target.transition_to(
    state=t_correct_from_headline.target,
    condition=(
        "The customer indicates the response missed "
        "their intent or corrects the agent"
    ),
)
```

### Why this matters

With full-dump responses, intent mismatch means the user reads 800 wrong words, gets frustrated, and leaves. With pacing, the misalignment surfaces in Turn 2 after 2 sentences. The correction is low-friction and you only burned one RAG call on the wrong intent instead of the user's entire patience. Progressive disclosure is also progressive error detection.

---

## Pattern 2: Empty / Low-Quality Retrieval

The RAG pipeline won't always find good documents. The query might be valid but the corpus doesn't cover it, or reranker confidence is low across all candidates. The current journey assumes `retrieve_and_generate` always returns a usable answer. Without this pattern, the agent confidently paces out a hallucinated or thin answer.

### Tool Change (modify `tools/retrieve.py`)

Add a quality signal to the tool result. Use whatever confidence metric your V3 pipeline already has — max reranker score, number of candidates above threshold, or generator self-assessment.

```python
@p.tool
async def retrieve_and_generate(
    context: p.ToolContext,
    query: str,
) -> p.ToolResult:
    # ... existing pipeline code ...

    # Assess retrieval quality
    # Option A: reranker confidence
    max_score = max(score for _, score in reranked) if reranked else 0.0
    # Option B: number of candidates above threshold
    good_candidates = sum(1 for _, s in reranked if s > 0.5)

    quality = "good" if good_candidates >= 2 else "low"

    return p.ToolResult(data={
        "full_answer": full_response,
        "retrieval_quality": quality,
        "source_docs": [d["doc_id"] for d, _ in reranked],
    })
```

### Journey Branch (add to `journey.py`)

After the Retrieve state, branch on quality before reaching Headline:

```python
# After t2 (retrieve), add a low-quality branch BEFORE t3 (headline)
# The existing t3 transition handles the "good" case.
# Add a new transition for the "low" case:

t_low_quality = await t2.target.transition_to(
    chat_state=(
        "Acknowledge that you don't have strong information "
        "on this specific topic"
    ),
    condition=(
        "The retrieval quality is low or the retrieved answer "
        "does not adequately address the customer's question"
    ),
    description=(
        "Be honest that you don't have great coverage on this. "
        "Ask a clarifying question to try a different angle, "
        "or offer to address a related topic you do have "
        "coverage for. Do NOT make up information."
    ),
)

# Give the user a chance to rephrase
t_rephrase = await t_low_quality.target.transition_to(
    tool_state=rewrite_query,
    condition="The customer rephrases or clarifies their question",
)
await t_rephrase.target.transition_to(
    tool_state=retrieve_and_generate,
)
# This merges back into the existing retrieve -> headline flow

# Or the user gives up
await t_low_quality.target.transition_to(
    state=t4c.target,  # Close state
    condition=(
        "The customer does not want to rephrase or "
        "wants to move on"
    ),
)
```

### Why this matters

Confidently delivering a bad answer is worse than admitting you don't know. This is especially important in banking where wrong financial information has real consequences. The pattern lets the agent fail gracefully and gives the user a chance to rephrase before giving up.

---

## Pattern 3: "I Already Know That" Skip Signal

Different from expertise detection. The user says "yeah I know about PMI, what else?" They're not confused, not disengaged, not correcting you — they're telling you to skip a specific topic and move to the next one. Without this, the agent might keep explaining PMI because it's the "next layer" in the cached answer.

### Guideline (add to `guidelines/pacing.py`)

```python
await agent.create_guideline(
    condition=(
        "The customer indicates they already know about "
        "the current topic and want to move on, such as "
        "'I know that', 'skip that', 'what else', or "
        "'anything else I should know'"
    ),
    action=(
        "Acknowledge briefly and move to the next distinct "
        "topic from the cached answer. Do not re-explain "
        "or elaborate on what they said they already know."
    ),
)
```

### Why this is a guideline, not a journey state

This fires within the existing Expand loop. The agent is already in the Expand state — the guideline modifies the behavior of that state (skip to next topic instead of going deeper on current topic). No new journey states needed.

### How it interacts with other guidelines

This is distinct from expertise detection. Expertise detection says "this user knows finance, pace faster across the board." Skip signal says "this user knows THIS SPECIFIC THING, move past it." Both can be true simultaneously — an expert might still want to hear about closing costs but skip the PMI explanation.

---

## Pattern 4: Latency Acknowledgment on First Turn

The first turn runs `rewrite_query` then `retrieve_and_generate` — two tool calls including the full RAG pipeline. This could be 3-5 seconds of silence. The user types a question and stares at nothing. A one-line acknowledgment before retrieval makes the wait feel intentional rather than broken.

### Journey Change (modify `journey.py`)

Insert an acknowledgment chat state before the tool states:

```python
# REPLACE the current State 1 (direct to rewrite_query)
# WITH an acknowledgment first:

t0 = await journey.initial_state.transition_to(
    chat_state="Briefly acknowledge the question",
    description=(
        "Say something like 'Good question, let me pull up "
        "the details on that.' or 'Let me check on that for "
        "you.' Keep it to ONE sentence. This is just to "
        "acknowledge receipt before the retrieval runs. Do NOT "
        "attempt to answer the question yet."
    ),
)

# Then proceed to rewrite
t1 = await t0.target.transition_to(
    tool_state=rewrite_query,
)

# Rest of the journey unchanged — t2, t3, etc. chain from t1
```

### When to include this

- **Include it** if your RAG pipeline typically takes 3+ seconds
- **Skip it** if retrieval completes in under 2 seconds — the extra turn adds more latency than it saves in perceived wait time

### Trade-off

This adds one extra turn to every conversation. The user sees "Let me look into that" then waits for the actual answer. It's a UX improvement for slow pipelines but unnecessary overhead for fast ones. Measure your pipeline latency first, then decide.

---

## Implementation Order

Add these patterns AFTER the core system from IMPLEMENTATION_SPEC.md is working:

1. **Pattern 2 (Empty retrieval)** — add first, this prevents the worst failure mode (confidently delivering bad answers)
2. **Pattern 1 (Correction)** — add second, handles the most common conversational repair
3. **Pattern 3 (Skip signal)** — add third, improves pacing for engaged users
4. **Pattern 4 (Latency acknowledgment)** — add last, and only if pipeline latency warrants it

## Updated Verification Checklist

Add these to the existing checklist:

- [ ] **Correction from headline:** User says "no I meant refinancing" after a mortgage headline → agent asks clarifying question, then re-retrieves
- [ ] **Correction from expand:** User says "that's not what I asked" mid-expansion → same correction flow
- [ ] **Low quality retrieval:** Query about a topic not in corpus → agent admits gap, offers to try different angle
- [ ] **Rephrase after low quality:** User rephrases after "I don't have great info" → new retrieval cycle
- [ ] **Skip signal:** User says "I know about PMI, what else?" → agent skips PMI, goes to next topic
- [ ] **Skip signal vs expertise:** Expert user who skips one topic still gets detailed info on the next topic
- [ ] **Latency acknowledgment (if implemented):** First turn shows brief "let me look into that" before retrieval silence
- [ ] **Conversation restart:** User finishes one topic ("thanks"), then asks about a new topic → new journey activates
