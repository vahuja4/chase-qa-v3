"""Test full discovery + extraction flow"""
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from playwright.async_api import async_playwright

# Category pages to discover articles from
CATEGORY_URLS = [
    "https://www.chase.com/personal/credit-cards/education",
    "https://www.chase.com/personal/banking/education",
    "https://www.chase.com/personal/mortgage/education",
    "https://www.chase.com/personal/auto/education",
]

NOISE_PATTERNS = [
    "Opens overlay", "Share to", "Share on email", "Print this article",
    "Continue\n", "More about", "Opens default"
]


def is_noise(text: str) -> bool:
    return any(p in text for p in NOISE_PATTERNS)


def extract_url_metadata(url: str) -> dict:
    path = url.replace("https://www.chase.com/personal/", "").strip("/")
    parts = path.split("/")
    meta = {"category": None, "subcategory": None, "slug": None}

    if parts[0] == "education":
        meta["category"] = "general"
    elif len(parts) >= 2 and parts[1] == "education":
        meta["category"] = parts[0]
        if len(parts) >= 3:
            meta["subcategory"] = parts[2]
        if len(parts) >= 4:
            meta["slug"] = parts[3]
    return meta


def is_article_url(url: str) -> bool:
    """Check if URL is an article (has subcategory and slug)."""
    meta = extract_url_metadata(url)
    return meta["slug"] is not None


async def discover_links(page, url: str) -> set:
    """Discover education links from a page."""
    links = set()
    try:
        anchors = await page.query_selector_all("a[href*='/education/']")
        for anchor in anchors:
            href = await anchor.get_attribute("href")
            if not href:
                continue

            # Build full URL
            if href.startswith("/"):
                href = "https://www.chase.com" + href

            parsed = urlparse(href)
            if parsed.netloc != "www.chase.com":
                continue

            # Normalize
            normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")

            # Skip social shares
            if any(x in href.lower() for x in ["twitter", "facebook", "pinterest", "linkedin"]):
                continue

            links.add(normalized)
    except Exception as e:
        print(f"  Error discovering links: {e}")

    return links


async def extract_article(page, url: str) -> dict | None:
    """Extract article content."""
    try:
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=15000)
        if resp.status != 200:
            return None

        # Title
        title = await page.title()
        title = re.sub(r"\s*\|\s*Chase.*$", "", title).strip()

        h1 = await page.query_selector("h1")
        if h1:
            h1_text = (await h1.inner_text()).strip()
            if h1_text and len(h1_text) > 5:
                title = h1_text

        # Body
        main = await page.query_selector("main, article, [role='main']")
        body_parts = []

        if main:
            paragraphs = await main.query_selector_all("p")
            for p in paragraphs:
                text = (await p.inner_text()).strip()
                if len(text) > 30 and not is_noise(text):
                    body_parts.append(text)

            list_items = await main.query_selector_all("li")
            for li in list_items:
                text = (await li.inner_text()).strip()
                if 15 < len(text) < 300 and not is_noise(text):
                    body_parts.append(f"- {text}")

        body = "\n\n".join(body_parts)

        if len(body) < 500:
            return None

        meta = extract_url_metadata(url)
        return {
            "url": url,
            "title": title,
            "body": body,
            "category": meta["category"],
            "subcategory": meta["subcategory"],
            "slug": meta["slug"],
            "publish_date": None,
            "crawled_at": datetime.now().isoformat(),
        }
    except Exception as e:
        print(f"  Error: {e}")
        return None


async def main():
    print("Phase 1: Discover article URLs from category pages\n")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        )

        # Step 1: Discover URLs from category pages
        all_article_urls = set()

        for cat_url in CATEGORY_URLS:
            print(f"Discovering from: {cat_url}")
            await page.goto(cat_url, wait_until="domcontentloaded", timeout=15000)
            links = await discover_links(page, cat_url)

            # Filter to article URLs only
            articles = [l for l in links if is_article_url(l)]
            print(f"  Found {len(articles)} article URLs")
            all_article_urls.update(articles)
            await asyncio.sleep(0.5)

        print(f"\nTotal unique article URLs discovered: {len(all_article_urls)}")

        # Step 2: Crawl sample articles (2 from each category)
        print("\n" + "="*60)
        print("Phase 2: Extract content from sample articles\n")

        # Group by category and take 2 from each
        by_category = {}
        for url in all_article_urls:
            meta = extract_url_metadata(url)
            cat = meta["category"]
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(url)

        sample_urls = []
        for cat, urls in by_category.items():
            sample_urls.extend(sorted(urls)[:2])
            print(f"  {cat}: {len(urls)} articles (sampling 2)")

        articles = []
        for url in sample_urls:
            print(f"\nCrawling: {url}")
            article = await extract_article(page, url)
            if article:
                articles.append(article)
                print(f"  ✓ {article['title'][:50]}... ({len(article['body'])} chars)")
            else:
                print(f"  ✗ Skipped (too short or error)")
            await asyncio.sleep(0.5)

        await browser.close()

    # Save results
    output = Path("data/test_articles.json")
    output.parent.mkdir(exist_ok=True)
    with open(output, "w") as f:
        json.dump(articles, f, indent=2)

    # Save discovered URLs
    with open("data/discovered_urls.json", "w") as f:
        json.dump(sorted(all_article_urls), f, indent=2)

    print(f"\n{'='*60}")
    print(f"RESULTS:")
    print(f"  Articles extracted: {len(articles)}")
    print(f"  All discovered URLs saved to: data/discovered_urls.json")
    print(f"  Sample articles saved to: {output}")

    # Preview one article
    if articles:
        print(f"\n{'='*60}")
        print("SAMPLE ARTICLE:")
        a = articles[0]
        print(f"Title: {a['title']}")
        print(f"Category: {a['category']} / {a['subcategory']}")
        print(f"URL: {a['url']}")
        print(f"\nBody preview:\n{a['body'][:800]}...")


if __name__ == "__main__":
    asyncio.run(main())
