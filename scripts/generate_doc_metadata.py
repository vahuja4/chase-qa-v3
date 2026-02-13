"""
Generate document metadata using Claude Opus.

For each document, generates:
- A short summary (1-2 sentences)
- 5 important questions the doc can answer

Run once to create data/documents_with_metadata.json
"""

import json
import os
import anthropic
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Anthropic client
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

METADATA_PROMPT = """Analyze this document and provide:

1. A SHORT SUMMARY (1-2 sentences max) that captures what this document is about. Focus on the main topics and practical information it provides.

2. Exactly 5 QUESTIONS that someone might ask that this document can answer. These should be natural questions a user would ask, not academic. Mix of simple and complex.

Document Title: {title}

Document Content:
{text}

Respond with JSON only:
{{
  "summary": "1-2 sentence summary here",
  "questions": [
    "Question 1?",
    "Question 2?",
    "Question 3?",
    "Question 4?",
    "Question 5?"
  ]
}}"""


def generate_metadata(doc: dict) -> dict:
    """Generate summary and questions for a single document."""
    prompt = METADATA_PROMPT.format(title=doc['title'], text=doc['text'])

    response = client.messages.create(
        model="claude-sonnet-4-20250514",  # Using Sonnet for cost efficiency, still high quality
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )

    text = response.content[0].text.strip()

    # Strip markdown fences if present
    if text.startswith("```"):
        lines = text.split('\n')
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = '\n'.join(lines)

    try:
        parsed = json.loads(text)
        return {
            "summary": parsed.get("summary", ""),
            "questions": parsed.get("questions", [])[:5]  # Ensure max 5
        }
    except json.JSONDecodeError as e:
        print(f"  JSON parse error for {doc['title']}: {e}")
        return {"summary": "", "questions": []}


def main():
    # Load documents
    input_path = Path("data/documents.json")
    output_path = Path("data/documents_with_metadata.json")

    with open(input_path) as f:
        docs = json.load(f)

    print(f"Generating metadata for {len(docs)} documents...")

    # Process each document
    enriched_docs = []
    for i, doc in enumerate(docs):
        print(f"[{i+1}/{len(docs)}] {doc['title'][:50]}...")

        metadata = generate_metadata(doc)

        enriched_doc = {
            **doc,
            "summary": metadata["summary"],
            "questions": metadata["questions"]
        }
        enriched_docs.append(enriched_doc)

        # Show progress
        print(f"  Summary: {metadata['summary'][:80]}...")
        print(f"  Questions: {len(metadata['questions'])}")

    # Save enriched documents
    with open(output_path, 'w') as f:
        json.dump(enriched_docs, f, indent=2)

    print(f"\nSaved to {output_path}")
    print(f"Total documents: {len(enriched_docs)}")


if __name__ == "__main__":
    main()
