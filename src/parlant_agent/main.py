import asyncio

from dotenv import load_dotenv
import parlant.sdk as p
from parlant.core.engines.alpha.canned_response_generator import PreambleConfiguration

from src.parlant_agent.agent_description import AGENT_DESCRIPTION
from src.parlant_agent.glossary import GLOSSARY_TERMS
from src.parlant_agent.journey import create_qa_journey
from src.parlant_agent.guidelines.pacing import create_pacing_guidelines
from src.parlant_agent.guidelines.safety import create_safety_guidelines

load_dotenv()


async def main():
    async with p.Server(nlp_service=p.NLPServices.openai) as server:

        # ── 1. Create the agent ─────────────────────────────
        agent = await server.create_agent(
            name="Chase Financial Advisor",
            description=AGENT_DESCRIPTION,
            preamble_config=PreambleConfiguration(
                examples=[
                    "Good question, let me look into that",
                    "Let me pull up the details on that",
                    "That's an important consideration",
                    "Great question",
                    "Absolutely",
                    "Got it",
                ],
            ),
        )

        # ── 2. Register glossary terms ──────────────────────
        for term, definition in GLOSSARY_TERMS:
            await agent.create_term(
                name=term,
                description=definition,
            )

        # ── 3. Create the Q&A journey ──────────────────────
        await create_qa_journey(agent)

        # ── 4. Create pacing guidelines (agent-level) ──────
        await create_pacing_guidelines(agent)

        # ── 5. Create safety guidelines (agent-level) ──────
        await create_safety_guidelines(agent)

        print("Agent setup complete.")
        print(f"Agent ID: {agent.id}")

    # Server starts listening after exiting the async with block.
    # __aexit__ starts uvicorn, runs evaluations, and blocks until shutdown.


if __name__ == "__main__":
    asyncio.run(main())
