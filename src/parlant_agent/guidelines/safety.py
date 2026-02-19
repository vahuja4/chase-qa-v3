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
        criticality=p.Criticality.HIGH,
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
        criticality=p.Criticality.HIGH,
    )
