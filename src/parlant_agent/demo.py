"""Interactive demo for the Parlant-based Chase Q&A agent.

Usage:
    1. Start the server:  PYTHONPATH=src python -m src.parlant_agent.main
    2. In another terminal: PYTHONPATH=src python -m src.parlant_agent.demo
"""

import time

from parlant.client import ParlantClient


def wait_for_reply(client, session_id, last_offset):
    """Poll for the next agent message after last_offset."""
    for _ in range(30):  # up to ~30s
        events = client.sessions.list_events(
            session_id=session_id,
            min_offset=last_offset + 1,
            source="ai_agent",
            kinds="message",
        )
        if events:
            return events[-1]
        time.sleep(1)
    return None


def demo():
    client = ParlantClient(base_url="http://localhost:8800")

    # Get the agent
    agents = client.agents.list()
    if not agents:
        print("No agents found. Run main.py first.")
        return
    agent = agents[0]
    print(f"Using agent: {agent.name} ({agent.id})")

    # Create a session
    session = client.sessions.create(agent_id=agent.id)
    print(f"Session: {session.id}")

    test_messages = [
        "What do I need to know about getting a mortgage?",
        "Not really sure, this is all new to me",
        "What's PMI?",
        "Ok makes sense. What about closing costs?",
        "No I think I'm good. Thanks!",
    ]

    last_offset = -1

    for msg in test_messages:
        print(f"\n{'='*60}")
        print(f"Customer: {msg}")
        print(f"{'='*60}")

        event = client.sessions.create_event(
            session_id=session.id,
            kind="message",
            source="customer",
            message=msg,
        )
        last_offset = event.offset

        reply = wait_for_reply(client, session.id, last_offset)
        if reply:
            last_offset = reply.offset
            content = reply.data.get("message", "") if isinstance(reply.data, dict) else str(reply.data)
            print(f"\nAgent: {content}")
        else:
            print("\n[No reply within 30s]")


if __name__ == "__main__":
    demo()
