import parlant.sdk as p


async def create_pacing_guidelines(agent: p.Agent):
    """Create agent-level pacing guidelines.

    These control information density per turn based on user signals.
    They are agent-level (not journey-scoped) so they apply universally.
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

    # ── Correction Handling ─────────────────────────────────────────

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
