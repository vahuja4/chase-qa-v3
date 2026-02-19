import parlant.sdk as p

from src.parlant_agent.tools.rewrite_query import rewrite_query
from src.parlant_agent.tools.retrieve import retrieve_and_generate


async def create_qa_journey(agent: p.Agent) -> p.Journey:
    """Create the Financial Q&A journey with progressive disclosure.

    State flow:
        Rewrite -> Retrieve -> Headline -> Expand (loop) -> Close
                                              |
                                              +-> Acknowledge -> Rewrite -> Retrieve -> Share -> Expand

    Correction flow (from Headline or Expand):
        Correct -> Rewrite -> Retrieve -> back to Headline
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
    await t4a.target.transition_to(
        state=t4a.target,
        condition="The customer continues engaging and the cached answer still has relevant content",
    )

    # ── Branch: user asks beyond cached answer ──────────────────────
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

    # ── Correction: user says "that's not what I meant" ─────────────
    # From Headline
    t_correct_h = await t3.target.transition_to(
        chat_state="Acknowledge the misunderstanding and ask a clarifying question",
        condition="The customer indicates the response missed their intent or corrects the agent",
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

    # From Expand
    t_correct_e = await t4a.target.transition_to(
        chat_state="Acknowledge the misunderstanding and ask a clarifying question",
        condition="The customer indicates the response missed their intent or corrects the agent",
    )

    # Re-use the same correction flow
    await t_correct_e.target.transition_to(
        state=t_correct_h.target,
    )

    return journey
