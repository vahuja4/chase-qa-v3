#!/usr/bin/env python3
"""
Chase Education Q&A - Interactive CLI

A conversational Q&A system for Chase Bank financial education content.
"""

import sys
sys.path.insert(0, 'src')

from pipeline import ConversationalQA


def print_response(response: dict):
    """Pretty print a response."""
    print()
    print("-" * 60)

    # Show query rewrite if it happened
    if response['query_was_rewritten']:
        print(f"[Interpreted as: \"{response['rewritten_query']}\"]")
        print()

    status = response["status"]

    if status == "out_of_scope":
        print(f"[OUT OF SCOPE]")
        print(f"\n{response['refusal_reason']}")
        if response['suggested_followup']:
            print(f"\nSuggestion: {response['suggested_followup']}")

    elif status == "insufficient_context":
        print(f"[INSUFFICIENT CONTEXT]")
        print(f"\n{response['refusal_reason']}")
        if response['suggested_followup']:
            print(f"\nSuggestion: {response['suggested_followup']}")

    else:
        if status == "partial":
            print("[PARTIAL ANSWER - some claims unverified]")

        print(f"\n{response['answer']}")

        if response['citations']:
            print(f"\nCitations ({len(response['citations'])}):")
            for i, c in enumerate(response['citations'], 1):
                print(f"\n  [{i}] Claim: {c['claim']}")
                print(f"      Source: \"{c['source_sentence']}\"")
                print(f"      From: {c['source_title']}")
                print(f"      URL: {c['source_url']}")

        if response['low_confidence_warnings']:
            print(f"\nWarnings:")
            for w in response['low_confidence_warnings']:
                print(f"  - {w}")

    print("-" * 60)
    print(f"{response['disclaimer']}")
    print()


def main():
    print("=" * 60)
    print("Chase Education Q&A")
    print("=" * 60)
    print("\nInitializing...")

    qa = ConversationalQA()
    conversation_history = []

    print("\nReady! Ask questions about credit cards, banking, mortgages, or auto.")
    print("Type 'quit' to exit, 'clear' to reset conversation.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ('quit', 'exit', 'q'):
            print("Goodbye!")
            break

        if query.lower() == 'clear':
            conversation_history = []
            print("Conversation cleared.\n")
            continue

        if query.lower() == 'history':
            if conversation_history:
                print("\nConversation history:")
                for turn in conversation_history:
                    role = "You" if turn["role"] == "user" else "Assistant"
                    print(f"  {role}: {turn['content'][:50]}...")
            else:
                print("No conversation history.")
            print()
            continue

        # Get response
        response = qa.answer(
            query,
            conversation_history=conversation_history if conversation_history else None
        )

        print_response(response)

        # Update conversation history
        conversation_history.append({
            "role": "user",
            "content": query
        })

        # Build assistant message for history
        if response["answer"]:
            assistant_content = response["answer"]
        elif response["refusal_reason"]:
            # Include refusal and suggestion so follow-ups can reference them
            assistant_content = response["refusal_reason"]
            if response["suggested_followup"]:
                assistant_content += f" {response['suggested_followup']}"
        else:
            assistant_content = None

        if assistant_content:
            conversation_history.append({
                "role": "assistant",
                "content": assistant_content
            })


if __name__ == "__main__":
    main()
