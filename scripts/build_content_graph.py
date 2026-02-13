"""
Build Content Graph from Chase Education Center

Crawls article pages to extract:
- Internal cross-links (body vs footer)
- Tags/topics
- Section headings

Output: data/content_graph.json
"""

import json
import re
import time
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from collections import defaultdict
from pathlib import Path

# Rate limiting
REQUEST_DELAY = 1.0  # seconds between requests

# Education URL pattern
EDUCATION_URL_PATTERN = re.compile(r'chase\.com/personal/[^/]+/education/')


def is_education_url(url: str) -> bool:
    """Check if URL is a Chase education article."""
    return bool(EDUCATION_URL_PATTERN.search(url))


def normalize_url(url: str) -> str:
    """Normalize URL for comparison (remove trailing slash, fragment, query)."""
    parsed = urlparse(url)
    path = parsed.path.rstrip('/')
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def fetch_page(url: str) -> str | None:
    """Fetch page HTML with error handling."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"  Error fetching {url}: {e}")
        return None


def extract_article_data(html: str, url: str) -> dict:
    """
    Extract structured data from article HTML.

    Returns:
        {
            "headings": [...],
            "tags": [...],
            "body_links": [...],  # strong signal - inline links in paragraphs
            "footer_links": [...],  # weak signal - card sections, recommendations
        }
    """
    soup = BeautifulSoup(html, 'html.parser')

    # Extract section headings (h2, h3)
    headings = []
    for h in soup.find_all(['h2', 'h3']):
        text = h.get_text(strip=True)
        if text and len(text) < 200:  # Filter out garbage
            headings.append(text)

    # Extract tags/topics
    tags = []
    for container in soup.find_all(['div', 'section'], class_=re.compile(r'tag|topic|category', re.I)):
        for link in container.find_all('a'):
            tag_text = link.get_text(strip=True)
            if tag_text and len(tag_text) < 50:
                tags.append(tag_text.lower())

    for label in soup.find_all(string=re.compile(r'Topics?:|Tags?:|Categories?:', re.I)):
        parent = label.find_parent()
        if parent:
            for link in parent.find_all('a'):
                tag_text = link.get_text(strip=True)
                if tag_text and len(tag_text) < 50:
                    tags.append(tag_text.lower())

    # Extract internal education links with STRICT body detection
    body_links = []
    footer_links = []

    for a in soup.find_all('a', href=True):
        href = a['href']
        full_url = urljoin(url, href)

        if not is_education_url(full_url):
            continue

        normalized = normalize_url(full_url)
        if normalized == normalize_url(url):  # Skip self-links
            continue

        # STRICT BODY LINK DETECTION:
        # A true body link must be inside a <p> or <li> that contains
        # substantial text (not just the link itself)
        is_body_link = False

        # Walk up to find parent <p> or <li>
        parent = a.find_parent(['p', 'li'])
        if parent:
            # Get all text in parent
            parent_text = parent.get_text(strip=True)
            link_text = a.get_text(strip=True)

            # Body link criteria:
            # 1. Parent has substantial text beyond just the link
            # 2. Not in a list that looks like a "what to read next" section
            non_link_text = parent_text.replace(link_text, '').strip()

            if len(non_link_text) > 50:  # Substantial surrounding text
                # Check it's not in a card/recommendation container
                card_container = a.find_parent(class_=lambda x: x and any(
                    k in str(x).lower() for k in ['card', 'recommend', 'related', 'next', 'more-article']
                ))

                # Check it's not in a ul/ol that's a "read next" list
                list_parent = a.find_parent(['ul', 'ol'])
                in_read_next_list = False
                if list_parent:
                    # Check if list is preceded by "what to read" type heading
                    prev = list_parent.find_previous_sibling(['h2', 'h3', 'h4', 'p', 'div'])
                    if prev:
                        prev_text = prev.get_text(strip=True).lower()
                        if any(k in prev_text for k in ['read next', 'related', 'more article', 'you might', 'also like']):
                            in_read_next_list = True

                if not card_container and not in_read_next_list:
                    is_body_link = True

        if is_body_link:
            if normalized not in body_links:
                body_links.append(normalized)
        else:
            if normalized not in footer_links:
                footer_links.append(normalized)

    return {
        "headings": headings[:10],
        "tags": list(set(tags))[:10],
        "body_links": body_links,
        "footer_links": footer_links
    }


def build_graph(documents: list) -> dict:
    """
    Build content graph from documents.

    Returns:
        {
            "nodes": {url: {title, category, tags, headings}},
            "edges": [
                {"source": url, "target": url, "type": "body_link"|"footer_link"|"shared_tag", "weight": float}
            ]
        }
    """
    nodes = {}
    edges = []
    url_to_doc = {d['url']: d for d in documents}

    print(f"Building graph from {len(documents)} documents...")

    for i, doc in enumerate(documents):
        url = doc['url']
        print(f"[{i+1}/{len(documents)}] {doc['title'][:50]}...")

        # Fetch page
        html = fetch_page(url)
        if not html:
            # Create node with minimal data
            nodes[url] = {
                "title": doc['title'],
                "category": doc['category'],
                "tags": [],
                "headings": []
            }
            continue

        # Extract data
        data = extract_article_data(html, url)

        # Create node
        nodes[url] = {
            "title": doc['title'],
            "category": doc['category'],
            "tags": data['tags'],
            "headings": data['headings']
        }

        # Create edges for body links (strong)
        for target_url in data['body_links']:
            if target_url in url_to_doc or any(normalize_url(d['url']) == target_url for d in documents):
                edges.append({
                    "source": url,
                    "target": target_url,
                    "type": "body_link",
                    "weight": 1.0
                })

        # Create edges for footer links (weak)
        for target_url in data['footer_links']:
            if target_url in url_to_doc or any(normalize_url(d['url']) == target_url for d in documents):
                edges.append({
                    "source": url,
                    "target": target_url,
                    "type": "footer_link",
                    "weight": 0.3
                })

        # Rate limiting
        time.sleep(REQUEST_DELAY)

    # Add shared_tag edges
    print("\nBuilding shared tag edges...")
    tag_to_urls = defaultdict(list)
    for url, node in nodes.items():
        for tag in node['tags']:
            tag_to_urls[tag].append(url)

    for tag, urls in tag_to_urls.items():
        if len(urls) > 1 and len(urls) < 20:  # Skip very common tags
            for i, url1 in enumerate(urls):
                for url2 in urls[i+1:]:
                    edges.append({
                        "source": url1,
                        "target": url2,
                        "type": "shared_tag",
                        "tag": tag,
                        "weight": 0.5
                    })

    return {"nodes": nodes, "edges": edges}


def main():
    # Load documents
    with open("data/documents_with_metadata.json") as f:
        documents = json.load(f)

    print(f"Loaded {len(documents)} documents")

    # Build graph
    graph = build_graph(documents)

    # Save graph
    output_path = Path("data/content_graph.json")
    with open(output_path, 'w') as f:
        json.dump(graph, f, indent=2)

    # Print stats
    print(f"\n=== Graph Stats ===")
    print(f"Nodes: {len(graph['nodes'])}")
    print(f"Edges: {len(graph['edges'])}")

    edge_types = defaultdict(int)
    for e in graph['edges']:
        edge_types[e['type']] += 1

    print(f"\nEdge types:")
    for t, count in edge_types.items():
        print(f"  {t}: {count}")

    # Sample edges
    print(f"\nSample body_link edges:")
    body_edges = [e for e in graph['edges'] if e['type'] == 'body_link'][:5]
    for e in body_edges:
        source_title = graph['nodes'].get(e['source'], {}).get('title', 'Unknown')
        target_title = graph['nodes'].get(e['target'], {}).get('title', 'Unknown')
        print(f"  {source_title[:30]} → {target_title[:30]}")

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
