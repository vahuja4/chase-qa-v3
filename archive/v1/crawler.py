"""
Chase Education Center Crawler

Crawls Chase's financial education content across credit cards, banking,
mortgage, and auto sections.
"""

import asyncio
import json
import re
import random
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse
from typing import Optional

from playwright.async_api import async_playwright, Page, Browser


# Seed URLs to start crawling from
SEED_URLS = [
    "https://www.chase.com/personal/education",
    "https://www.chase.com/personal/credit-cards/education",
    "https://www.chase.com/personal/banking/education",
    "https://www.chase.com/personal/mortgage/education",
    "https://www.chase.com/personal/auto/education",
]

# URL patterns to follow (regex)
ALLOWED_PATTERNS = [
    r"^/personal/credit-cards/education(/[\w-]+)*/?$",
    r"^/personal/banking/education(/[\w-]+)*/?$",
    r"^/personal/mortgage/education(/[\w-]+)*/?$",
    r"^/personal/auto/education(/[\w-]+)*/?$",
    r"^/personal/education/?$",
]

# Patterns to exclude (pagination, etc.)
EXCLUDED_PATTERNS = [
    r"\.\d+\.html$",  # .2.html, .3.html, etc.
    r"/page/\d+",     # /page/2, /page/3, etc.
]

# Realistic browser headers
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
]


def is_allowed_url(url: str) -> bool:
    """Check if URL matches allowed patterns and doesn't match excluded patterns."""
    parsed = urlparse(url)
    path = parsed.path

    # Check exclusions first
    for pattern in EXCLUDED_PATTERNS:
        if re.search(pattern, path):
            return False

    # Check if matches any allowed pattern
    for pattern in ALLOWED_PATTERNS:
        if re.match(pattern, path):
            return True

    return False


def extract_url_metadata(url: str) -> dict:
    """Extract category, subcategory, and slug from URL path."""
    parsed = urlparse(url)
    path = parsed.path.strip("/")
    parts = path.split("/")

    # Expected structure: personal/[category]/education/[subcategory]/[slug]
    # or: personal/[category]/education/[subcategory]
    # or: personal/education (main hub)

    metadata = {
        "category": None,
        "subcategory": None,
        "slug": None,
    }

    if len(parts) >= 2 and parts[0] == "personal":
        if parts[1] == "education":
            # Main education hub
            metadata["category"] = "general"
        elif len(parts) >= 3 and parts[2] == "education":
            # Product-specific education
            metadata["category"] = parts[1]  # credit-cards, banking, mortgage, auto

            if len(parts) >= 4:
                metadata["subcategory"] = parts[3]

            if len(parts) >= 5:
                metadata["slug"] = parts[4]

    return metadata


class ChaseEducationCrawler:
    """Crawler for Chase Education Center content."""

    def __init__(self, output_path: str = "data/articles.json", min_body_length: int = 500):
        self.output_path = Path(output_path)
        self.min_body_length = min_body_length
        self.visited_urls: set[str] = set()
        self.discovered_urls: set[str] = set()
        self.articles: list[dict] = []
        self.browser: Optional[Browser] = None

    async def setup_browser(self):
        """Initialize Playwright browser with realistic settings."""
        playwright = await async_playwright().start()
        self.browser = await playwright.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
            ]
        )

    async def create_page(self) -> Page:
        """Create a new page with realistic browser settings."""
        context = await self.browser.new_context(
            user_agent=random.choice(USER_AGENTS),
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
            timezone_id="America/New_York",
        )

        page = await context.new_page()

        # Add extra headers
        await page.set_extra_http_headers({
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
        })

        return page

    async def random_delay(self, min_sec: float = 0.5, max_sec: float = 1.5):
        """Add random delay between requests."""
        delay = random.uniform(min_sec, max_sec)
        await asyncio.sleep(delay)

    async def extract_links(self, page: Page, base_url: str) -> set[str]:
        """Extract all relevant links from a page."""
        links = set()

        try:
            # Get all anchor elements
            anchors = await page.query_selector_all("a[href]")

            for anchor in anchors:
                href = await anchor.get_attribute("href")
                if not href:
                    continue

                # Convert to absolute URL
                full_url = urljoin(base_url, href)

                # Normalize URL (remove fragments and query params)
                parsed = urlparse(full_url)
                normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                normalized = normalized.rstrip("/")

                # Check if it's a Chase education URL we should follow
                # Exclude social share links and non-chase domains
                if (parsed.netloc == "www.chase.com"
                    and is_allowed_url(full_url)
                    and "twitter" not in href.lower()
                    and "facebook" not in href.lower()
                    and "pinterest" not in href.lower()
                    and "linkedin" not in href.lower()):
                    links.add(normalized)

        except Exception as e:
            print(f"  Error extracting links: {e}")

        return links

    async def extract_article_content(self, page: Page, url: str) -> Optional[dict]:
        """Extract article content from a page."""
        try:
            # Wait for content to load (domcontentloaded is faster than networkidle)
            await page.wait_for_load_state("domcontentloaded", timeout=15000)

            # Try to extract title
            title = None

            # Try h1 first
            h1 = await page.query_selector("h1")
            if h1:
                title = await h1.inner_text()

            # Fall back to title tag
            if not title:
                title_tag = await page.title()
                if title_tag:
                    # Clean up title (remove " | Chase" suffix, etc.)
                    title = re.sub(r"\s*\|\s*Chase.*$", "", title_tag).strip()

            if not title:
                print(f"  No title found for {url}")
                return None

            # Extract main body content
            body_parts = []

            # Try various content selectors common on Chase's site
            content_selectors = [
                "article",
                "main",
                "[role='main']",
                ".article-content",
                ".content-body",
                ".page-content",
                "#main-content",
            ]

            content_element = None
            for selector in content_selectors:
                content_element = await page.query_selector(selector)
                if content_element:
                    break

            # Patterns to filter out from body text
            noise_patterns = [
                "Opens overlay",
                "Share to",
                "Share on email",
                "Print this article",
                "Continue\n",
                "More about",
            ]

            def is_noise(text: str) -> bool:
                return any(p in text for p in noise_patterns)

            if content_element:
                # Extract paragraphs
                paragraphs = await content_element.query_selector_all("p")
                for p in paragraphs:
                    text = await p.inner_text()
                    text = text.strip()
                    if text and len(text) > 20 and not is_noise(text):
                        body_parts.append(text)

                # Extract headings (h2, h3) - skip if they look like related content
                headings = await content_element.query_selector_all("h2, h3")
                heading_texts = []
                for h in headings:
                    text = await h.inner_text()
                    text = text.strip()
                    if text and not is_noise(text):
                        heading_texts.append(text)

                # Extract list items - skip share buttons and related articles
                list_items = await content_element.query_selector_all("li")
                for li in list_items:
                    text = await li.inner_text()
                    text = text.strip()
                    # Skip short items, share buttons, and related article cards
                    if text and 10 < len(text) < 300 and not is_noise(text):
                        body_parts.append(f"- {text}")

            body = "\n\n".join(body_parts)

            # Check minimum body length
            if len(body) < self.min_body_length:
                print(f"  Body too short ({len(body)} chars) for {url}")
                return None

            # Try to extract publish date
            publish_date = None
            date_selectors = [
                "time[datetime]",
                "[class*='date']",
                "[class*='publish']",
                "meta[property='article:published_time']",
            ]

            for selector in date_selectors:
                date_el = await page.query_selector(selector)
                if date_el:
                    if selector.startswith("meta"):
                        publish_date = await date_el.get_attribute("content")
                    elif selector.startswith("time"):
                        publish_date = await date_el.get_attribute("datetime")
                    else:
                        publish_date = await date_el.inner_text()

                    if publish_date:
                        publish_date = publish_date.strip()
                        break

            # Extract URL metadata
            url_meta = extract_url_metadata(url)

            return {
                "url": url,
                "title": title.strip(),
                "body": body,
                "category": url_meta["category"],
                "subcategory": url_meta["subcategory"],
                "slug": url_meta["slug"],
                "publish_date": publish_date,
                "crawled_at": datetime.now().isoformat(),
            }

        except Exception as e:
            print(f"  Error extracting content from {url}: {e}")
            return None

    async def crawl_page(self, url: str, page: Page) -> tuple[Optional[dict], set[str]]:
        """Crawl a single page, extracting content and links."""
        print(f"Crawling: {url}")

        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=30000)

            if not response:
                print(f"  No response from {url}")
                return None, set()

            if response.status != 200:
                print(f"  HTTP {response.status} for {url}")
                return None, set()

            # Extract links for discovery
            links = await self.extract_links(page, url)

            # Extract article content
            article = await self.extract_article_content(page, url)

            return article, links

        except Exception as e:
            print(f"  Error crawling {url}: {e}")
            return None, set()

    async def crawl(self, max_pages: Optional[int] = None, specific_urls: Optional[list[str]] = None):
        """
        Main crawl method.

        Args:
            max_pages: Maximum number of pages to crawl (None for unlimited)
            specific_urls: If provided, only crawl these specific URLs (skip discovery)
        """
        await self.setup_browser()
        page = await self.create_page()

        try:
            if specific_urls:
                # Crawl specific URLs only
                urls_to_crawl = list(specific_urls)
            else:
                # Start with seed URLs for discovery
                urls_to_crawl = list(SEED_URLS)
                self.discovered_urls.update(SEED_URLS)

            pages_crawled = 0

            while urls_to_crawl:
                if max_pages and pages_crawled >= max_pages:
                    print(f"\nReached max pages limit ({max_pages})")
                    break

                url = urls_to_crawl.pop(0)

                # Normalize URL
                url = url.rstrip("/")

                if url in self.visited_urls:
                    continue

                self.visited_urls.add(url)

                # Add delay between requests
                if pages_crawled > 0:
                    await self.random_delay()

                # Crawl the page
                article, new_links = await self.crawl_page(url, page)
                pages_crawled += 1

                if article:
                    self.articles.append(article)
                    print(f"  Extracted: {article['title'][:50]}...")

                # Add newly discovered links to queue (only in discovery mode)
                if not specific_urls:
                    for link in new_links:
                        if link not in self.discovered_urls and link not in self.visited_urls:
                            self.discovered_urls.add(link)
                            urls_to_crawl.append(link)
                            print(f"  Discovered: {link}")

            print(f"\n{'='*60}")
            print(f"Crawl complete!")
            print(f"Pages visited: {len(self.visited_urls)}")
            print(f"Articles extracted: {len(self.articles)}")
            print(f"Total URLs discovered: {len(self.discovered_urls)}")

        finally:
            await page.context.close()
            await self.browser.close()

    def save_articles(self):
        """Save extracted articles to JSON file."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(self.articles, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(self.articles)} articles to {self.output_path}")

    def get_discovered_urls(self) -> list[str]:
        """Return list of all discovered URLs."""
        return sorted(self.discovered_urls)


async def test_crawl():
    """Test crawl with a few specific pages."""
    # Test URLs - one from each category
    test_urls = [
        "https://www.chase.com/personal/credit-cards/education/basics/what-is-a-credit-card",
        "https://www.chase.com/personal/banking/education/basics/what-is-a-checking-account",
        "https://www.chase.com/personal/mortgage/education/buying-a-home/what-is-a-mortgage",
        "https://www.chase.com/personal/auto/education/basics/what-is-an-auto-loan",
        "https://www.chase.com/personal/credit-cards/education",  # Category page for link discovery
    ]

    crawler = ChaseEducationCrawler(
        output_path="data/test_articles.json",
        min_body_length=100  # Lower threshold for testing
    )

    await crawler.crawl(specific_urls=test_urls)
    crawler.save_articles()

    return crawler.articles


async def full_crawl():
    """Run full crawl of all education content."""
    crawler = ChaseEducationCrawler(
        output_path="data/articles.json",
        min_body_length=500
    )

    await crawler.crawl()
    crawler.save_articles()

    return crawler.articles


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        print("Running test crawl (5 pages)...")
        asyncio.run(test_crawl())
    else:
        print("Running full crawl...")
        asyncio.run(full_crawl())
