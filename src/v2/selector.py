"""
LLM-Based Document Selection for V2 Pipeline

Batched boolean judgments - 3-4 docs per call, parallel execution.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from llm_client import chat_completion


SELECTION_PROMPT = """You are a document relevance judge for a Chase Bank financial education Q&A system.

IMPORTANT: All documents in this corpus ARE Chase's official educational content. Any financial advice in these documents IS Chase's recommendation. When users ask "What does Chase recommend...", they are asking what Chase's educational articles say on the topic.

Given a user query and a list of documents, determine which documents would help answer the query.

Each document shows:
- Title
- Summary (what the doc covers)
- Questions (what the doc can answer)
- Excerpt (query-relevant text, if found)

SELECTION CRITERIA:
- Mark 1 if the document addresses the query's topic, even if using different terminology
- Mark 1 if the document would help answer the user's underlying question
- Mark 0 if the document is only tangentially related or shares keywords without substance
- If multiple documents cover the same topic, prefer the most specific one
- Aim to select 3-8 relevant documents

Respond with JSON:
{
  "query_needs": "What is the user really trying to learn?",
  "doc_analysis": [
    {"doc_index": 0, "relevant_because": "reason" or "not_relevant_because": "reason"}
  ],
  "results": [1, 0, 1, ...]
}"""


def extract_query_relevant_excerpt(query: str, text: str, max_chars: int = 200) -> str:
    """
    Extract an excerpt from text that contains query-relevant terms.

    Returns the most relevant sentence/excerpt, or empty string if none found.
    """
    # Extract key terms from query (lowercase, remove common words)
    stopwords = {'what', 'is', 'the', 'a', 'an', 'of', 'to', 'and', 'or', 'for', 'in', 'on', 'how', 'do', 'i', 'my', 'does', 'can', 'between'}
    query_terms = [w.lower() for w in re.findall(r'\w+', query) if w.lower() not in stopwords and len(w) > 2]

    if not query_terms:
        return ""

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)

    # Score each sentence by query term matches
    best_sentence = ""
    best_score = 0

    for sentence in sentences:
        sentence_lower = sentence.lower()
        score = sum(1 for term in query_terms if term in sentence_lower)
        if score > best_score:
            best_score = score
            best_sentence = sentence

    if best_score > 0 and best_sentence:
        # Truncate if too long
        if len(best_sentence) > max_chars:
            best_sentence = best_sentence[:max_chars] + "..."
        return best_sentence.strip()

    return ""


def select_docs_batch(query: str, docs: list, model: str = None) -> list:
    """
    Judge relevance of a batch of documents.

    Args:
        query: User's question
        docs: List of docs with 'doc_id', 'title', 'summary', 'questions', 'text'
        model: Optional model key to use

    Returns:
        List of doc_ids that are relevant
    """
    # Build the document list for the prompt
    doc_list = ""
    for i, doc in enumerate(docs):
        doc_list += f"\n[{i}] {doc['title']}\n"

        # Add summary if available
        if doc.get('summary'):
            doc_list += f"    Summary: {doc['summary']}\n"

        # Add questions if available
        if doc.get('questions'):
            questions_str = "; ".join(doc['questions'][:5])
            doc_list += f"    Questions: {questions_str}\n"

        # Get query-relevant excerpt from full text
        text = doc.get('text', '')
        if text:
            excerpt = extract_query_relevant_excerpt(query, text)
            if excerpt:
                doc_list += f"    Excerpt: {excerpt}\n"

    user_content = f"""Query: {query}

Documents:
{doc_list}

Which documents would help answer this query? Return 1 for relevant, 0 for not relevant."""

    result = chat_completion(
        messages=[
            {"role": "system", "content": SELECTION_PROMPT},
            {"role": "user", "content": user_content}
        ],
        max_tokens=500,
        temperature=0,
        model=model
    )

    try:
        text = result.strip()

        # Extract JSON from response - handle preamble text before code block
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()
        elif not text.startswith('{'):
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                text = text[start:end + 1]

        # Clean newlines inside JSON string values
        def clean_json_string(match):
            s = match.group(0)
            return s.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
        text = re.sub(r'"[^"]*"', clean_json_string, text)

        parsed = json.loads(text)
        # Extract results from ARQ response
        judgments = parsed.get("results", [])

        # Collect relevant doc_ids
        relevant = []
        for i, judgment in enumerate(judgments):
            if i < len(docs) and judgment == 1:
                relevant.append(docs[i]["doc_id"])

        return relevant
    except:
        # On parse error, return all docs (be inclusive)
        return [d["doc_id"] for d in docs]


def _deduplicate_doc_families(selected_ids: list, documents: list, query: str) -> list:
    """
    Deduplicate near-identical document families (e.g., credit score guides at
    different score levels). Keeps at most one doc per family — the one whose
    title number is closest to any number mentioned in the query, or the first
    selected if the query has no number.
    """
    # Define families by title pattern (number stripped)
    FAMILY_PATTERN = re.compile(r'\d+')

    # Build lookup
    id_to_doc = {d["doc_id"]: d for d in documents}

    # Group selected docs into families
    families = {}  # normalized_title -> [(doc_id, number_in_title)]
    standalone = []

    for doc_id in selected_ids:
        doc = id_to_doc.get(doc_id)
        if not doc:
            standalone.append(doc_id)
            continue

        title = doc["title"]
        normalized = FAMILY_PATTERN.sub("N", title)
        numbers = FAMILY_PATTERN.findall(title)

        if numbers and normalized != title:
            families.setdefault(normalized, []).append((doc_id, numbers))
        else:
            standalone.append(doc_id)

    # For each family with >1 member, pick the best one
    query_numbers = [int(n) for n in FAMILY_PATTERN.findall(query)]
    deduped = list(standalone)

    for normalized, members in families.items():
        if len(members) == 1:
            deduped.append(members[0][0])
            continue

        if query_numbers:
            # Pick the doc whose title number is closest to a query number
            target = query_numbers[0]
            best = min(members, key=lambda m: min(abs(int(n) - target) for n in m[1]))
            deduped.append(best[0])
        else:
            # No number in query — keep the first selected
            deduped.append(members[0][0])

    return deduped


def select_relevant_documents(query: str, documents: list, batch_size: int = 4, model: str = None) -> list:
    """
    Select relevant documents using batched LLM calls.

    Args:
        query: User's question
        documents: List of all candidate documents
        batch_size: Documents per batch (default 4)
        model: Optional model key to use

    Returns:
        List of doc_ids that are relevant
    """
    if not documents:
        return []

    # Shuffle documents to ensure diversity within each batch
    # (prevents batches of only similar docs like multiple credit score guides)
    import random
    shuffled_docs = documents.copy()
    random.shuffle(shuffled_docs)

    # Split into batches
    batches = []
    for i in range(0, len(shuffled_docs), batch_size):
        batches.append(shuffled_docs[i:i + batch_size])

    # Run batches in parallel
    relevant_ids = []
    with ThreadPoolExecutor(max_workers=len(batches)) as executor:
        futures = [
            executor.submit(select_docs_batch, query, batch, model)
            for batch in batches
        ]
        for future in futures:
            relevant_ids.extend(future.result())

    # Deduplicate doc families (e.g., 7 credit score guides → 1)
    deduped_ids = _deduplicate_doc_families(relevant_ids, documents, query)

    return deduped_ids


def load_documents(path: str = "data/documents_with_metadata.json") -> list:
    """Load documents from JSON file (with metadata by default)."""
    with open(path) as f:
        return json.load(f)


def get_documents_by_category(documents: list, categories: list) -> list:
    """Filter documents by category."""
    return [d for d in documents if d["category"] in categories]


if __name__ == "__main__":
    # Quick test
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    # Filter by category
    mortgage_docs = get_documents_by_category(docs, ["mortgage"])
    print(f"Mortgage docs: {len(mortgage_docs)}")

    # Test selection
    query = "What credit score do I need for a mortgage?"
    relevant = select_relevant_documents(query, mortgage_docs)
    print(f"\nQuery: {query}")
    print(f"Relevant docs: {relevant}")
