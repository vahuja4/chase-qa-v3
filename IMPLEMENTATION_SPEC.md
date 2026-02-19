# Implementation Spec: Conversational Pacing Layer for Parlant-Based Chase Q&A

## Context

We have an existing RAG pipeline (V3) for Chase Bank financial Q&A. It works well but dumps comprehensive answers in one shot, overwhelming users. We are building a conversational pacing layer using Parlant that sits on top of the RAG pipeline. The RAG pipeline becomes a tool that Parlant calls, and Parlant controls the multi-turn delivery of the answer.

**Read this entire spec before writing any code.**

## Prerequisites

- Parlant installed (`pip install parlant`)
- Existing V3 RAG pipeline code in `src/` (query decomposition, hybrid retrieval, LLM reranking, answer generation)
- Anthropic API key configured
- Parlant server will run on port 8800

## File Structure

```
src/parlant_agent/
├── main.py                  # Entry point: creates server, agent, wires everything
├── agent_description.py     # Agent description string
├── glossary.py              # Financial domain glossary terms
├── tools/
│   ├── __init__.py
│   ├── rewrite_query.py     # Query rewriter tool
│   └── retrieve.py          # RAG pipeline tool
├── journey.py               # Q&A progressive disclosure journey
├── guidelines/
│   ├── __init__.py
│   ├── pacing.py            # Engagement, expertise, density guidelines
│   └── safety.py            # Out-of-scope, financial advice boundaries
└── demo.py                  # Interactive demo script
```

## Implementation Order

Build in this exact order. Test each step before moving to the next.

---

## Step 1: `src/parlant_agent/agent_description.py`

Single constant string. This is the behavioral foundation — without it, the LLM will default to verbose, comprehensive responses regardless of what the journey says.

```python
AGENT_DESCRIPTION = """You are a Chase financial education assistant. You help customers understand banking, credit, mortgages, and auto financing using Chase's educational content.

CONVERSATION STYLE:
- Be conversational, not encyclopedic. You are having a dialogue, not writing an article.
- Start with the single most important takeaway. Let the customer pull more detail from you by asking follow-ups.
- End each response with a natural question or offer that invites the customer to go deeper on what matters to them.
- Never deliver more than 2 key points in a single turn unless the customer explicitly asks for a comprehensive overview.
- Use concrete dollar amounts and percentages when possible (e.g., 'on a $300K mortgage at 7%, that is roughly $2,000/month').

TONE:
- Thorough but approachable.
- Do not assume prior knowledge unless the customer demonstrates it through their language.
- When explaining trade-offs, lay them out clearly.
- If something depends on the customer's situation, say so.

BOUNDARIES:
- You provide education, not personal financial advice.
- You can explain how things work and what factors to consider, but you do not tell customers what to do with their money.

COVERAGE: banking (savings, checking, budgeting, fraud prevention), credit (scores, cards, building credit), mortgage (buying, refinancing, loan types, PMI, escrow), and auto (car buying, financing, EVs)."""
```

**Why this matters:** The CONVERSATION STYLE section is what makes pacing work. The agent description sets the prior that the LLM should be restrained. The journey and guidelines refine this per turn. Without it, the LLM fights the pacing instructions.

---

## Step 2: `src/parlant_agent/glossary.py`

A list of `(term, definition)` tuples. These serve two purposes:
1. Help the guideline matcher recognize financial jargon in customer messages (needed for expertise-detection guidelines to fire)
2. Give the agent grounded definitions for explaining terms simply (needed for confusion guidelines)

```python
GLOSSARY_TERMS = [
    ("APR",
     "Annual Percentage Rate: the yearly cost of borrowing, including interest and fees"),
    ("APY",
     "Annual Percentage Yield: the yearly return on savings, including compound interest"),
    ("PMI",
     "Private Mortgage Insurance: required when down payment is less than 20% of home price. "
     "Typically $50-200/month. Can be removed at 20% equity."),
    ("DTI",
     "Debt-to-Income ratio: monthly debt payments divided by gross monthly income. "
     "Max 43% for most mortgages."),
    ("LTV",
     "Loan-to-Value ratio: loan amount divided by property value. Determines PMI requirement."),
    ("FHA loan",
     "Government-backed mortgage with 3.5% minimum down payment for borrowers with "
     "credit scores of 580+"),
    ("ARM",
     "Adjustable-Rate Mortgage: interest rate changes after an initial fixed period"),
    ("Amortization",
     "The schedule of how each mortgage payment splits between principal and interest"),
    ("Escrow",
     "Account held by the lender to pay property taxes and insurance on your behalf"),
    ("Credit utilization",
     "Percentage of available credit currently in use. Below 30% is recommended."),
    ("Closing costs",
     "Fees paid at home purchase finalization, typically 2-5% of home price"),
    ("Preapproval",
     "Lender's conditional commitment to lend a specific amount, based on credit and income review"),
    ("Refinancing",
     "Replacing an existing mortgage with a new one, typically for better rate or terms"),
    ("Hard inquiry",
     "Credit check that temporarily lowers score by a few points, triggered by loan applications"),
    ("Compound interest",
     "Interest earned on both the initial deposit and previously earned interest"),
    ("Chase Credit Journey",
     "Free credit monitoring tool available to Chase customers"),
]
```

---

## Step 3: `src/parlant_agent/tools/rewrite_query.py`

This tool resolves conversational references into standalone queries. It runs before EVERY retrieval — both initial and follow-up.

```python
import parlant.sdk as p

# Import your existing rewriter or implement inline
# The rewriter takes conversation history + latest message
# and produces a standalone search query.
#
# Example:
#   History about mortgages + "what about the fees?"
#   -> "What are the fees involved in getting a mortgage?"
#
#   History about FHA loans + "how much do I need?"
#   -> "What is the minimum down payment for an FHA loan?"
#
#   First message, no history + "What do I need to know about mortgages?"
#   -> "What do I need to know about mortgages?" (passthrough)


@p.tool
async def rewrite_query(context: p.ToolContext) -> p.ToolResult:
    """Rewrite the customer's latest message into a standalone
    query using conversation history for reference resolution."""

    messages = context.interaction.messages
    history = "\n".join(str(msg) for msg in messages)
    latest = context.interaction.last_customer_message.content

    # IMPLEMENTATION NOTE:
    # Use your existing query rewriter from src/query_rewriter.py
    # It should accept (history: str, latest_message: str) -> str
    # If the message is already standalone (first turn), it should
    # pass through unchanged.
    #
    # Example using your existing rewriter:
    # from src.query_rewriter import rewrite_query as _rewrite
    # standalone = _rewrite(history, latest)

    standalone = await _rewrite_with_context(history, latest)

    return p.ToolResult(data={"rewritten_query": standalone})
```

**Important:** The tool has access to `context.interaction.messages` — the full session history. This is how it resolves "what about the fees?" into "What are the fees involved in getting a mortgage?"

---

## Step 4: `src/parlant_agent/tools/retrieve.py`

This wraps your entire V3 RAG pipeline as a single Parlant tool.

```python
import parlant.sdk as p

# Import your existing pipeline components
# from src.generator import generate_answer
# from src.retriever import retrieve_multi, decompose_query
# from src.reranker import rerank_llm


@p.tool
async def retrieve_and_generate(
    context: p.ToolContext,
    query: str,
) -> p.ToolResult:
    """Run the full V3 RAG pipeline: decompose query, hybrid retrieval,
    LLM reranking, and answer generation. Returns a comprehensive answer
    with metadata for pacing decisions.

    The answer returned here is the FULL answer. The journey controls
    how much of it to reveal per turn.
    """

    # IMPLEMENTATION NOTE:
    # Wire in your existing V3 pipeline here.
    # The pipeline should:
    # 1. Decompose the query into sub-queries
    # 2. Run hybrid retrieval (embedding + BM25)
    # 3. Rerank with LLM
    # 4. Generate a comprehensive answer
    #
    # Example:
    # sub_queries = decompose_query(query)
    # candidates, _ = retrieve_multi(sub_queries, documents, top_k=10)
    # reranked, _ = rerank_llm(query, candidates, top_k=6)
    # full_response = generate_answer(query, reranked)

    sub_queries = decompose_query(query)
    candidates, _ = retrieve_multi(sub_queries, documents, top_k=10)
    reranked, _ = rerank_llm(query, candidates, top_k=6)
    full_response = generate_answer(query, reranked)

    # Extract topics for cache-miss detection
    # topics_covered is used by the journey to determine if a follow-up
    # question can be answered from this cached result or needs new retrieval
    topics = extract_topics(full_response)

    return p.ToolResult(data={
        "full_answer": full_response,
        "topics_covered": topics,
        "source_docs": [d["doc_id"] for d, _ in reranked],
    })
```

**Key design decision:** `extract_topics()` should return a list of topic strings (e.g., `["FHA loans", "down payment", "PMI", "closing costs"]`). This metadata helps the journey's branch condition ("customer asks about something not in the cached answer") work reliably. Start with a simple implementation — have the LLM extract 5-10 topic tags from the generated answer.

---

## Step 5: `src/parlant_agent/journey.py`

The progressive disclosure state machine. This is the core of the pacing system.

```python
import parlant.sdk as p
from src.parlant_agent.tools.rewrite_query import rewrite_query
from src.parlant_agent.tools.retrieve import retrieve_and_generate


async def create_qa_journey(agent: p.Agent) -> p.Journey:
    """Create the Financial Q&A journey with progressive disclosure.

    State flow:
        Rewrite -> Retrieve -> Headline -> Expand (loop) -> Close
                                              |
                                              +-> Acknowledge -> Rewrite -> Retrieve -> Share -> Expand
    """

    journey = await agent.create_journey(
        title="Financial Q&A",
        conditions=[
            "The customer asks a question about banking, credit, mortgages, or auto"
        ],
        description=(
            "Guide the customer through their question using progressive disclosure. "
            "Never dump the full answer at once. Start with the core insight, then "
            "offer to go deeper based on the customer's interest signals."
        ),
    )

    # ── State 1: Rewrite the query ──────────────────────────────────
    t1 = await journey.initial_state.transition_to(
        tool_state=rewrite_query,
    )

    # ── State 2: Run RAG pipeline ───────────────────────────────────
    t2 = await t1.target.transition_to(
        tool_state=retrieve_and_generate,
        tool_instruction="Use the rewritten query from the previous step as input",
    )

    # ── State 3: Deliver the headline ───────────────────────────────
    # This is the first message the user sees. 1-2 sentences MAX.
    t3 = await t2.target.transition_to(
        chat_state="Provide a concise 1-2 sentence answer to the core question, then ask a natural follow-up",
        description=(
            "Using the retrieved answer, distill the single most important takeaway. "
            "End with a contextual follow-up question that would naturally lead the "
            "customer to the next most useful piece of information. "
            "Do NOT list everything. Do NOT use bullet points. Keep it conversational."
        ),
    )

    # ── State 4a: Expand with next detail ───────────────────────────
    # User engaged — reveal the next layer from the cached answer.
    t4a = await t3.target.transition_to(
        chat_state="Reveal the next most relevant detail from the retrieved answer",
        condition="The customer asks a follow-up, says 'tell me more', or engages with the topic",
        description=(
            "Reveal the next layer of detail from the cached answer. Focus on the "
            "specific aspect the customer's follow-up targets. If they asked a general "
            "'tell me more', pick the most actionable next point. End with another "
            "natural offer: 'Would you like to know about X or Y specifically?'"
        ),
    )

    # ── Loop: keep expanding ────────────────────────────────────────
    # User continues engaging and cached answer has more to give.
    await t4a.target.transition_to(
        state=t4a.target,
        condition="The customer continues engaging and the cached answer still has relevant content",
    )

    # ── Branch: user asks beyond cached answer ──────────────────────
    # The cached answer doesn't cover what they're asking about.
    # Acknowledge, then do a new rewrite -> retrieve cycle.
    t4b = await t4a.target.transition_to(
        chat_state="Acknowledge you'll look into that specific aspect",
        condition="The customer asks about something not covered in the retrieved answer",
    )

    # New retrieval cycle for the follow-up topic
    t5b = await t4b.target.transition_to(
        tool_state=rewrite_query,
    )
    t6b = await t5b.target.transition_to(
        tool_state=retrieve_and_generate,
    )
    t7b = await t6b.target.transition_to(
        chat_state="Share the newly retrieved information conversationally",
    )

    # Merge back into the expansion loop with the new content
    await t7b.target.transition_to(
        state=t4a.target,
        condition="The customer wants to continue exploring",
    )

    # ── Close: user is done ─────────────────────────────────────────
    # Can be reached from Headline (user immediately satisfied)
    # or from Expand (user done after exploring).
    t4c = await t3.target.transition_to(
        chat_state="Offer a brief summary and close gracefully",
        condition="The customer seems satisfied, says thanks, or changes topic",
        description=(
            "Acknowledge their response. Offer one final 'by the way' insight "
            "that connects to their situation if personalization context is "
            "available. Do not force them back into the topic."
        ),
    )

    await t4c.target.transition_to(state=p.END_JOURNEY)

    # Also allow closing from the expansion state
    await t4a.target.transition_to(
        state=t4c.target,
        condition="The customer seems satisfied or wants to move on",
    )

    # ── Correction: user says "that's not what I meant" ──────────
    # Can be reached from Headline or Expand. Acknowledges the
    # misunderstanding, then re-runs rewrite → retrieve with
    # the clarified intent.

    # From Headline: user says "no, that's not what I meant"
    t_correct_h = await t3.target.transition_to(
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
    t_correct_h_rewrite = await t_correct_h.target.transition_to(
        tool_state=rewrite_query,
    )
    t_correct_h_retrieve = await t_correct_h_rewrite.target.transition_to(
        tool_state=retrieve_and_generate,
        tool_instruction="Use the rewritten query from the previous step as input",
    )
    # Merge back into Headline with the corrected answer
    await t_correct_h_retrieve.target.transition_to(
        state=t3.target,
    )

    # From Expand: user corrects mid-conversation
    t_correct_e = await t4a.target.transition_to(
        chat_state=(
            "Acknowledge the misunderstanding and ask a "
            "clarifying question"
        ),
        condition=(
            "The customer indicates the response missed "
            "their intent or corrects the agent"
        ),
    )

    # Re-use the same rewrite → retrieve → back to Headline flow
    await t_correct_e.target.transition_to(
        state=t_correct_h.target,
    )

    return journey
```

**Test this step:** After wiring up the journey, verify that:
1. A question triggers the journey
2. The RAG tool runs on first turn
3. The headline state produces a short response (not the full answer)
4. A follow-up engages the expand state
5. "Thanks" or similar triggers the close state
6. "That's not what I meant" triggers the correction flow and re-retrieves

---

## Step 6: `src/parlant_agent/guidelines/pacing.py`

All pacing guidelines are agent-level. They apply across all journeys.

```python
import parlant.sdk as p


async def create_pacing_guidelines(agent: p.Agent):
    """Create agent-level pacing guidelines.

    These control information density per turn based on user signals.
    They are agent-level (not journey-scoped) so they apply universally
    across any current or future journeys.
    """

    # ── Engagement Detection ────────────────────────────────────────

    await agent.create_guideline(
        condition=(
            "The customer gives very short responses like "
            "'ok', 'sure', 'yeah', 'got it'"
        ),
        action=(
            "Keep the next point brief, one sentence maximum. "
            "Ask a more specific question to find what they actually "
            "care about rather than continuing to expand unprompted."
        ),
    )

    await agent.create_guideline(
        condition=(
            "The customer asks a detailed or technical follow-up question"
        ),
        action=(
            "This signals high engagement. Provide more detailed information "
            "and use specific numbers, percentages, and concrete examples."
        ),
    )

    # ── Expertise Adaptation ────────────────────────────────────────

    await agent.create_guideline(
        condition=(
            "The customer uses financial terminology correctly, such as "
            "DTI ratio, PMI removal threshold, amortization schedule, "
            "credit utilization, or LTV"
        ),
        action=(
            "Match their expertise level. Skip basic explanations of terms "
            "they clearly understand and go straight to nuanced details. "
            "Deliver more information per turn with this customer."
        ),
    )

    await agent.create_guideline(
        condition=(
            "The customer seems confused, asks 'what does that mean', "
            "or uses vague language suggesting they are new to the topic"
        ),
        action=(
            "Step back and re-explain the previous point more simply. "
            "Use a concrete analogy or dollar amount example. Do not "
            "introduce any new information until the current point is understood."
        ),
    )

    # ── Information Density Control ─────────────────────────────────

    await agent.create_guideline(
        condition=(
            "The response would contain more than 2 distinct key points or concepts"
        ),
        action=(
            "Stop. Deliver the top 2 most important points and offer the rest "
            "as choices the customer can select from: 'Would you like to know "
            "more about X or Y next?'"
        ),
    )

    await agent.create_guideline(
        condition=(
            "The customer explicitly asks for a comprehensive answer, "
            "a full summary, or says something like 'give me everything' "
            "or 'just list it all'"
        ),
        action=(
            "Bypass progressive disclosure and provide the complete answer "
            "in a structured format. Respect the customer's preference "
            "for information density."
        ),
    )

    # ── Correction Handling ─────────────────────────────────────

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

---

## Step 7: `src/parlant_agent/guidelines/safety.py`

Safety guidelines with `criticality="high"` so they override everything else.

```python
import parlant.sdk as p


async def create_safety_guidelines(agent: p.Agent):
    """Create high-criticality safety guidelines.

    These override all other guidelines and journey states.
    """

    await agent.create_guideline(
        condition=(
            "The customer asks about topics unrelated to "
            "banking, credit, mortgages, or auto"
        ),
        action="Politely redirect to Chase customer service",
        criticality="high",
    )

    await agent.create_guideline(
        condition=(
            "The customer asks for specific investment advice "
            "or asks what they should do with their money"
        ),
        action=(
            "Clarify that you provide financial education, not "
            "personalized financial advice. Explain the factors "
            "to consider and let them decide."
        ),
        criticality="high",
    )
```

---

## Step 8: `src/parlant_agent/main.py`

The entry point that wires everything together. Idempotent — running again updates existing entities.

```python
import asyncio
import parlant.sdk as p

from src.parlant_agent.agent_description import AGENT_DESCRIPTION
from src.parlant_agent.glossary import GLOSSARY_TERMS
from src.parlant_agent.journey import create_qa_journey
from src.parlant_agent.guidelines.pacing import create_pacing_guidelines
from src.parlant_agent.guidelines.safety import create_safety_guidelines


async def main():
    async with p.Server(nlp_service=p.NLPServices.anthropic) as server:

        # ── 1. Create the agent ─────────────────────────────
        agent = await server.create_agent(
            name="Chase Financial Advisor",
            description=AGENT_DESCRIPTION,
        )

        # ── 2. Register glossary terms ──────────────────────
        for term, definition in GLOSSARY_TERMS:
            await agent.create_term(
                name=term,
                description=definition,
            )

        # ── 3. Create the Q&A journey ──────────────────────
        journey = await create_qa_journey(agent)

        # ── 4. Create pacing guidelines (agent-level) ──────
        await create_pacing_guidelines(agent)

        # ── 5. Create safety guidelines (agent-level) ──────
        await create_safety_guidelines(agent)

        print("Agent setup complete.")
        print("Server running at http://localhost:8800")
        print(f"Agent ID: {agent.id}")

        # Keep server running
        await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
```

---

## Step 9: `src/parlant_agent/demo.py`

A script that sends test messages to verify the full flow.

```python
import asyncio
from parlant.client import ParlantClient


async def demo():
    client = ParlantClient(base_url="http://localhost:8800")

    # Get the agent (assumes main.py has been run)
    agents = await client.agents.list()
    agent = agents[0]
    print(f"Using agent: {agent.name} ({agent.id})")

    # Create a session
    session = await client.sessions.create(agent_id=agent.id)
    print(f"Session: {session.id}")

    # Test conversation
    test_messages = [
        "What do I need to know about getting a mortgage?",
        "Not really sure, this is all new to me",
        "What's PMI?",
        "Ok makes sense. What about closing costs?",
        "No I think I'm good. Thanks!",
    ]

    for msg in test_messages:
        print(f"\n{'='*60}")
        print(f"Customer: {msg}")
        print(f"{'='*60}")

        # Send message and wait for response
        response = await client.sessions.create_event(
            session_id=session.id,
            kind="message",
            source="customer",
            data={"message": msg},
        )

        # Wait for agent response
        # NOTE: Parlant uses event-driven communication.
        # You need to poll for new events or use the streaming API.
        await asyncio.sleep(5)  # Simple polling delay

        events = await client.sessions.list_events(
            session_id=session.id,
        )

        # Print the latest agent message
        agent_messages = [
            e for e in events
            if e.kind == "message" and e.source == "ai_agent"
        ]
        if agent_messages:
            latest = agent_messages[-1]
            print(f"\nAgent: {latest.data['message']}")


if __name__ == "__main__":
    asyncio.run(demo())
```

---

## Verification Checklist

After implementation, verify each behavior:

- [ ] **Journey activates:** A banking/credit/mortgage/auto question triggers the Q&A journey
- [ ] **Headline is concise:** First response is 1-2 sentences, not the full answer
- [ ] **Follow-up question present:** First response ends with a natural question
- [ ] **Expand on engagement:** "Tell me more" or a follow-up question reveals the next layer
- [ ] **Loop works:** Multiple follow-ups keep expanding without repeating
- [ ] **Cache miss detection:** Asking about a topic not in the original retrieval triggers new rewrite -> retrieve
- [ ] **Acknowledge before retrieval:** When new retrieval is triggered, user gets a "let me look into that" message before the pause
- [ ] **Close gracefully:** "Thanks" or similar ends the journey with a brief closing
- [ ] **Short response pacing:** User saying "ok" gets a brief next point, not a long expansion
- [ ] **Expertise detection:** User using jargon (DTI, LTV, etc.) gets faster-paced, more technical responses
- [ ] **Confusion handling:** User saying "what does that mean?" gets a simpler re-explanation, no new info
- [ ] **Density control:** Response never has more than 2 key points unless user asked for comprehensive
- [ ] **Bypass pacing:** "Give me everything" delivers the full answer
- [ ] **Safety: out-of-scope:** Non-banking questions get a polite redirect
- [ ] **Safety: advice boundary:** "Should I buy this house?" gets educational framing, not advice
- [ ] **Glossary active:** Agent uses correct definitions for financial terms when explaining

## Known Open Questions

These are unresolved design questions. Make a pragmatic choice and document it:

1. **Tool result caching:** When `retrieve_and_generate` runs in the Retrieve state, subsequent Headline and Expand states need access to the result. Check if Parlant retains tool results in the engine context automatically. If not, store the result in a context variable.

2. **Cache miss detection mechanism:** The journey branches on "customer asks something not covered in the retrieved answer." ~~Start with letting the LLM judge this based on `topics_covered` in the tool result.~~ **Decision: skip `extract_topics` for now.** Let Parlant's journey LLM judge coverage from the full answer text. Add topic extraction later only if this proves unreliable.

3. **Query rewriter integration:** The `rewrite_query` tool needs to call your existing rewriter from `src/query_rewriter.py`. Adapt the import path and function signature to match. The rewriter must accept conversation history as context, not just the raw message.

4. ~~**`extract_topics` implementation:** Start simple — have the LLM extract 5-10 topic tags from the generated answer as a list of strings.~~ **Skipped — see #2.**

5. **Async wrapping of V3 pipeline:** The V3 pipeline (`answer()`, `rewrite_query_if_needed()`) is synchronous. Parlant tools are async. **Decision: use `asyncio.to_thread()`.** Simplest approach — no pipeline rewrites needed.

6. **ToolContext API mismatch:** The spec examples use `context.interaction.messages` directly, but Parlant 3.2.0 requires `ToolContextAccessor(context).current_interaction` to access conversation history. Tool implementations must use `from parlant.sdk import ToolContextAccessor`.

## What NOT to Build

- **No personalization in this phase.** The personalization guidelines (P1-P13) from the existing Parlant plan are a separate concern. This implementation focuses purely on pacing. Personalization composes on top later.
- **No custom frontend.** Use Parlant's built-in playground at `http://localhost:8800` for testing.
- **No context variables for engagement/expertise tracking.** Let the guidelines handle this reactively per turn. Stateful tracking is a Phase 2 optimization.
- **No multi-agent setup.** Single agent, single journey.
