"""Full crawl of all discovered Chase Education articles"""
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from playwright.async_api import async_playwright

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


async def extract_article(page, url: str) -> dict | None:
    """Extract article content."""
    try:
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=20000)
        if resp.status != 200:
            print(f"  HTTP {resp.status}")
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
            print(f"  Too short ({len(body)} chars)")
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
    # Load discovered URLs
    with open("data/discovered_urls.json") as f:
        urls = json.load(f)

    print(f"Starting full crawl of {len(urls)} articles...\n")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        )

        articles = []
        failed = []

        for i, url in enumerate(urls, 1):
            print(f"[{i}/{len(urls)}] {url.split('/')[-1][:40]}...")

            article = await extract_article(page, url)
            if article:
                articles.append(article)
                print(f"  ✓ {len(article['body'])} chars")
            else:
                failed.append(url)

            # Brief delay between requests
            await asyncio.sleep(0.5)

        await browser.close()

    # Save results
    output = Path("data/articles.json")
    with open(output, "w") as f:
        json.dump(articles, f, indent=2)

    print(f"\n{'='*60}")
    print(f"CRAWL COMPLETE")
    print(f"  Successful: {len(articles)}")
    print(f"  Failed: {len(failed)}")
    print(f"  Output: {output}")

    if failed:
        print(f"\nFailed URLs:")
        for url in failed:
            print(f"  - {url}")

    # Stats by category
    by_cat = {}
    for a in articles:
        cat = a["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1

    print(f"\nArticles by category:")
    for cat, count in sorted(by_cat.items()):
        print(f"  {cat}: {count}")

    total_chars = sum(len(a["body"]) for a in articles)
    print(f"\nTotal content: {total_chars:,} characters")


if __name__ == "__main__":
    asyncio.run(main())
