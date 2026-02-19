import asyncio

import parlant.sdk as p
from parlant.sdk import ToolContextAccessor

from src.query_rewriter import rewrite_query_if_needed


def _parlant_messages_to_history(messages):
    """Convert Parlant InteractionMessages to the format expected by
    rewrite_query_if_needed: [{"role": "user"|"assistant", "content": str}]."""
    history = []
    for msg in messages:
        source = msg.source.value if hasattr(msg.source, "value") else str(msg.source)
        if source == "customer":
            history.append({"role": "user", "content": msg.content})
        elif source == "ai_agent":
            history.append({"role": "assistant", "content": msg.content})
    return history


@p.tool
async def rewrite_query(context: p.ToolContext) -> p.ToolResult:
    """Rewrite the customer's latest message into a standalone
    query using conversation history for reference resolution."""

    accessor = ToolContextAccessor(context)
    interaction = accessor.current_interaction

    messages = interaction.messages
    latest = interaction.last_customer_message.content

    # Convert to the format our rewriter expects
    history = _parlant_messages_to_history(messages)

    # Run synchronous rewriter in a thread
    result = await asyncio.to_thread(rewrite_query_if_needed, history, latest)

    return p.ToolResult(data={"rewritten_query": result["rewritten_query"]})
