"""
Scrape missing Chase education articles and merge into documents.json.

Compares URLs currently in data/documents.json against all known article URLs
from chase.com/personal/*/education subcategory pages, then crawls the missing ones.
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "archive" / "v1"))
from crawler import ChaseEducationCrawler

BASE = "https://www.chase.com"

# ── All known article URLs from chase.com/personal/*/education ──────────────
# Compiled from scraping all subcategory listing pages (Feb 2026)

ALL_ARTICLE_URLS = [
    # ── AUTO / buying ──
    f"{BASE}/personal/auto/education/buying/average-monthly-car-payment",
    f"{BASE}/personal/auto/education/buying/types-of-car-titles",
    f"{BASE}/personal/auto/education/buying/buying-a-car-from-a-junk-yard",
    f"{BASE}/personal/auto/education/buying/guide-to-buying-a-rental-car",
    f"{BASE}/personal/auto/education/buying/pros-and-cons-of-electric-cars",
    f"{BASE}/personal/auto/education/buying/what-is-msrp",
    f"{BASE}/personal/auto/education/buying/cost-to-own-an-electric-car",
    f"{BASE}/personal/auto/education/buying/what-to-know-about-out-the-door-price",
    f"{BASE}/personal/auto/education/buying/states-that-allow-non-resident-vehicle-registration",
    f"{BASE}/personal/auto/education/buying/what-is-a-pink-slip",
    f"{BASE}/personal/auto/education/buying/buying-a-car-before-buying-a-house",
    f"{BASE}/personal/auto/education/buying/buying-a-car-with-bad-credit",
    f"{BASE}/personal/auto/education/buying/can-you-buy-a-new-car-and-take-it-home-the-same-day",
    f"{BASE}/personal/auto/education/buying/ace-buying-your-first-car",
    f"{BASE}/personal/auto/education/buying/how-long-does-it-take-to-buy-a-car",
    f"{BASE}/personal/auto/education/buying/how-to-get-a-title-for-a-car",
    f"{BASE}/personal/auto/education/buying/pre-purchase-inspection",
    f"{BASE}/personal/auto/education/buying/buying-a-car-from-a-dealership",
    f"{BASE}/personal/auto/education/buying/car-broker",
    f"{BASE}/personal/auto/education/buying/when-is-the-best-time-to-buy-a-car",
    # ── AUTO / selling ──
    f"{BASE}/personal/auto/education/selling/how-to-fill-out-a-title-when-selling-a-car",
    f"{BASE}/personal/auto/education/selling/what-is-car-flipping-and-is-it-worth-it",
    f"{BASE}/personal/auto/education/selling/how-to-sell-a-car-with-a-lien",
    f"{BASE}/personal/auto/education/selling/how-to-sell-a-car",
    f"{BASE}/personal/auto/education/selling/how-to-trade-in-a-car-with-negative-equity",
    f"{BASE}/personal/auto/education/selling/best-color-for-car-resale",
    f"{BASE}/personal/auto/education/selling/how-to-transfer-a-car-loan-to-another-person",
    f"{BASE}/personal/auto/education/selling/one-car-family",
    # ── AUTO / leasing ──
    f"{BASE}/personal/auto/education/leasing/car-lease-incentives-what-you-need-to-know",
    f"{BASE}/personal/auto/education/leasing/leasing-vs-renting-a-car",
    f"{BASE}/personal/auto/education/leasing/what-is-the-lease-money-factor",
    f"{BASE}/personal/auto/education/leasing/lease-a-car-online",
    f"{BASE}/personal/auto/education/leasing/how-to-negotiate-a-car-lease",
    f"{BASE}/personal/auto/education/leasing/guide-to-leasing-a-car",
    f"{BASE}/personal/auto/education/leasing/pros-and-cons-of-leasing-a-car",
    f"{BASE}/personal/auto/education/leasing/can-you-lease-a-used-car",
    # ── AUTO / financing ──
    f"{BASE}/personal/auto/education/financing/how-commuting-affects-your-finances",
    f"{BASE}/personal/auto/education/financing/auto-loan-delinquency-what-is-it-and-how-it-impacts-you",
    f"{BASE}/personal/auto/education/financing/what-to-do-if-you-were-denied-an-auto-loan",
    f"{BASE}/personal/auto/education/financing/where-to-get-a-car-loan-bank-or-dealer",
    f"{BASE}/personal/auto/education/financing/pros-and-cons-of-having-a-co-signer-on-a-car-loan",
    f"{BASE}/personal/auto/education/financing/green-auto-loans-what-you-need-to-know",
    f"{BASE}/personal/auto/education/financing/how-to-get-a-car-loan-after-bankruptcy",
    f"{BASE}/personal/auto/education/financing/how-to-get-a-repossessed-car-back",
    # ── AUTO / maintenance ──
    f"{BASE}/personal/auto/education/maintenance/how-to-maximize-electric-vehicle-range",
    f"{BASE}/personal/auto/education/maintenance/maximizing-ev-performance-in-winter",
    f"{BASE}/personal/auto/education/maintenance/factors-affecting-electric-vehicle-charging-times",

    # ── BANKING / basics ──
    f"{BASE}/personal/banking/education/basics/bank-safe-deposit-box",
    f"{BASE}/personal/banking/education/basics/bill-management",
    f"{BASE}/personal/banking/education/basics/how-to-address-an-evelope",
    f"{BASE}/personal/banking/education/basics/bank-accounts-for-international-students",
    f"{BASE}/personal/banking/education/basics/online-banking-security",
    f"{BASE}/personal/banking/education/basics/supporting-parents-financially",
    f"{BASE}/personal/banking/education/basics/how-to-balance-a-checking-account",
    f"{BASE}/personal/banking/education/basics/how-to-endorse-a-check",
    f"{BASE}/personal/banking/education/basics/what-are-the-benefits-of-direct-deposit",
    f"{BASE}/personal/banking/education/basics/how-to-sign-over-a-check",
    f"{BASE}/personal/banking/education/basics/p2p-payments",
    f"{BASE}/personal/banking/education/basics/help-someone-manage-their-finances",
    f"{BASE}/personal/banking/education/basics/cash-a-check-without-a-bank-account",
    f"{BASE}/personal/banking/education/basics/how-to-fill-out-a-money-order",
    f"{BASE}/personal/banking/education/basics/bank-impersonation-scams",
    f"{BASE}/personal/banking/education/basics/cash-management",
    f"{BASE}/personal/banking/education/basics/joint-high-yield-savings-account",
    f"{BASE}/personal/banking/education/basics/compounding-growth",
    f"{BASE}/personal/banking/education/basics/benefits-full-service-banks",
    f"{BASE}/personal/banking/education/basics/apy-vs-interest-rate",
    # ── BANKING / budgeting-saving ──
    f"{BASE}/personal/banking/education/budgeting-saving/household-budgeting",
    f"{BASE}/personal/banking/education/budgeting-saving/short-and-long-term-plans",
    f"{BASE}/personal/banking/education/budgeting-saving/how-to-pay-off-student-loans",
    f"{BASE}/personal/banking/education/budgeting-saving/divorce-financial-preparation",
    f"{BASE}/personal/banking/education/budgeting-saving/break-bad-spending-habits",
    f"{BASE}/personal/banking/education/budgeting-saving/get-out-of-debt-and-start-saving",
    f"{BASE}/personal/banking/education/budgeting-saving/coping-with-financial-stress",
    f"{BASE}/personal/banking/education/budgeting-saving/how-can-i-save-for-a-car",
    f"{BASE}/personal/banking/education/budgeting-saving/short-term-financial-goals",
    f"{BASE}/personal/banking/education/budgeting-saving/ways-to-stretch-money",

    # ── CREDIT-CARDS / basics ──
    f"{BASE}/personal/credit-cards/education/basics/what-are-government-rates-for-car-rentals",
    f"{BASE}/personal/credit-cards/education/basics/guide-to-car-rentals-for-executive-travel",
    f"{BASE}/personal/credit-cards/education/basics/how-to-use-your-first-credit-card",
    f"{BASE}/personal/credit-cards/education/basics/change-billing-address-for-credit-card",
    f"{BASE}/personal/credit-cards/education/basics/what-are-digital-wallets",
    f"{BASE}/personal/credit-cards/education/basics/supporting-local-businesses-by-using-your-credit-card",
    f"{BASE}/personal/credit-cards/education/basics/using-starter-credit-card-abroad",
    f"{BASE}/personal/credit-cards/education/basics/easy-to-credit-cards-to-get",
    f"{BASE}/personal/credit-cards/education/basics/managing-credit-in-a-gig-economy",
    f"{BASE}/personal/credit-cards/education/basics/gas-station-credit-cards",
    f"{BASE}/personal/credit-cards/education/basics/making-interest-rates-easy-to-understand-for-child",
    f"{BASE}/personal/credit-cards/education/basics/types-of-business-travel",
    # ── CREDIT-CARDS / credit-score ──
    f"{BASE}/personal/credit-cards/education/credit-score/609-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/do-utility-payments-affect-your-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/582-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/what-is-a-bad-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/can-you-get-a-job-with-bad-credit",
    f"{BASE}/personal/credit-cards/education/credit-score/what-is-chase-credit-journey",
    f"{BASE}/personal/credit-cards/education/credit-score/500-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/520-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/570-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/580-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/585-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/590-credit-score",
    f"{BASE}/personal/credit-cards/education/credit-score/credit-monitoring-vs-identity-monitoring",
    # ── CREDIT-CARDS / rewards-benefits ──
    f"{BASE}/personal/credit-cards/education/rewards-benefits/maximize-credit-card-merchant-offers",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/why-hotels-need-your-credit-card",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/how-to-use-the-sapphire-preferred-hotel-credit",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/credit-card-for-international-travel",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/earn-miles-on-business-credit-card",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/5-times-points-on-lyft-rides",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/cash-back-card-for-home-improvement",
    f"{BASE}/personal/credit-cards/education/rewards-benefits/how-are-freedom-unlimited-and-freedom-rise-different",
    # ── CREDIT-CARDS / build-credit ──
    f"{BASE}/personal/credit-cards/education/build-credit/credit-builder-loans",
    f"{BASE}/personal/credit-cards/education/build-credit/credit-tradelines",
    f"{BASE}/personal/credit-cards/education/build-credit/rebuilding-credit",
    f"{BASE}/personal/credit-cards/education/build-credit/credit-challenges-in-a-gig-economy",
    f"{BASE}/personal/credit-cards/education/build-credit/side-hustles-to-help-pay-off-debt",
    f"{BASE}/personal/credit-cards/education/build-credit/debt-consolidation-loans-and-credit",
    f"{BASE}/personal/credit-cards/education/build-credit/goodwill-letters",
    f"{BASE}/personal/credit-cards/education/build-credit/guide-to-business-credit-reports",
    # ── CREDIT-CARDS / interest-apr ──
    f"{BASE}/personal/credit-cards/education/interest-apr/what-is-apr",
    f"{BASE}/personal/credit-cards/education/interest-apr/when-do-credit-cards-charge-interest",
    f"{BASE}/personal/credit-cards/education/interest-apr/credit-card-apr-rates",
    f"{BASE}/personal/credit-cards/education/interest-apr/what-is-deferred-interest",
    f"{BASE}/personal/credit-cards/education/interest-apr/how-do-credit-card-companies-determine-apr",
    f"{BASE}/personal/credit-cards/education/interest-apr/when-does-interest-start-to-accrue-on-credit-card",
    f"{BASE}/personal/credit-cards/education/interest-apr/how-to-score-lower-interest-rate-on-credit-card",
    f"{BASE}/personal/credit-cards/education/interest-apr/how-to-calculate-credit-card-apr-charges",
    f"{BASE}/personal/credit-cards/education/interest-apr/residual-interest-on-credit-card",
    f"{BASE}/personal/credit-cards/education/interest-apr/good-apr-for-credit-card",
    # ── CREDIT-CARDS / chase-cards ──
    f"{BASE}/personal/credit-cards/education/chase-cards/sapphire-reserve-for-business-flex-for-business",
    f"{BASE}/personal/credit-cards/education/chase-cards/upgrading-to-sapphire-reserve-from-sapphire-preferred",
    f"{BASE}/personal/credit-cards/education/chase-cards/ink-business-preferred-vs-ink-business-cash",
    f"{BASE}/personal/credit-cards/education/chase-cards/united-explorer-card-benefits",
    f"{BASE}/personal/credit-cards/education/chase-cards/best-united-credit-card",
    f"{BASE}/personal/credit-cards/education/chase-cards/southwest-rapid-rewards",
    f"{BASE}/personal/credit-cards/education/chase-cards/marriot-credit-card-best-for-me",

    # ── MORTGAGE / buying-a-home ──
    f"{BASE}/personal/mortgage/education/buying-a-home/guide-to-counteroffers",
    f"{BASE}/personal/mortgage/education/buying-a-home/can-you-tour-a-house-without-preapproval",
    f"{BASE}/personal/mortgage/education/buying-a-home/moving-to-louisville-kentucky",
    f"{BASE}/personal/mortgage/education/buying-a-home/mortgage-for-200k-home",
    f"{BASE}/personal/mortgage/education/buying-a-home/mortgage-payment-800k-home",
    f"{BASE}/personal/mortgage/education/buying-a-home/monthly-payment-350k-mortgage",
    f"{BASE}/personal/mortgage/education/buying-a-home/mortgage-for-a-300k-home",
    f"{BASE}/personal/mortgage/education/buying-a-home/buy-house-with-cash",
    f"{BASE}/personal/mortgage/education/buying-a-home/how-long-to-close-on-a-house",
    f"{BASE}/personal/mortgage/education/buying-a-home/buying-in-a-competitive-market",
    f"{BASE}/personal/mortgage/education/buying-a-home/how-to-buy-a-house-out-of-state",
    f"{BASE}/personal/mortgage/education/buying-a-home/cash-to-close",
    f"{BASE}/personal/mortgage/education/buying-a-home/escrow-waiver",
    # ── MORTGAGE / financing-a-home ──
    f"{BASE}/personal/mortgage/education/financing-a-home/mortgage-without-2-years-work-history",
    f"{BASE}/personal/mortgage/education/financing-a-home/mortgagee",
    f"{BASE}/personal/mortgage/education/financing-a-home/how-many-mortgages-can-you-have",
    f"{BASE}/personal/mortgage/education/financing-a-home/choosing-mortgage-term",
    f"{BASE}/personal/mortgage/education/financing-a-home/how-mortgage-calculator-can-help-you",
    f"{BASE}/personal/mortgage/education/financing-a-home/mortgage-self-employed",
    f"{BASE}/personal/mortgage/education/financing-a-home/types-of-home-loans",
    f"{BASE}/personal/mortgage/education/financing-a-home/buying-and-selling",
    f"{BASE}/personal/mortgage/education/financing-a-home/what-is-mortgage-amortization",
    f"{BASE}/personal/mortgage/education/financing-a-home/20-year-fixed-mortgage",
    f"{BASE}/personal/mortgage/education/financing-a-home/15-15-adjustable-rate-mortgage",
    f"{BASE}/personal/mortgage/education/financing-a-home/mortgage-note",
    f"{BASE}/personal/mortgage/education/financing-a-home/loan-amortization",
    f"{BASE}/personal/mortgage/education/financing-a-home/va-seller-concession",
    f"{BASE}/personal/mortgage/education/financing-a-home/va-loan-closing-costs",
    f"{BASE}/personal/mortgage/education/financing-a-home/va-loan-requirements",
    f"{BASE}/personal/mortgage/education/financing-a-home/what-you-need-for-down-payment",
    # ── MORTGAGE / finding-a-home ──
    f"{BASE}/personal/mortgage/education/finding-a-home/desert-homes",
    f"{BASE}/personal/mortgage/education/finding-a-home/what-does-active-under-contract-mean",
    f"{BASE}/personal/mortgage/education/finding-a-home/drive-by-vs-online-home-appraisal",
    f"{BASE}/personal/mortgage/education/finding-a-home/city-vs-country-living",
    f"{BASE}/personal/mortgage/education/finding-a-home/viewing-homes-during-covid-19",
    f"{BASE}/personal/mortgage/education/finding-a-home/sustainable-homes",
    # ── MORTGAGE / owning-a-home ──
    f"{BASE}/personal/mortgage/education/owning-a-home/homeowners-association-fees",
    f"{BASE}/personal/mortgage/education/owning-a-home/home-appreciation",
    f"{BASE}/personal/mortgage/education/owning-a-home/how-to-transfer-property",
    f"{BASE}/personal/mortgage/education/owning-a-home/home-improvement-grants-for-homeowners",
    f"{BASE}/personal/mortgage/education/owning-a-home/green-heating-and-cooling",
    f"{BASE}/personal/mortgage/education/owning-a-home/green-remodeling",
    f"{BASE}/personal/mortgage/education/owning-a-home/mother-in-law-suite",
    f"{BASE}/personal/mortgage/education/owning-a-home/patio-vs-porch",
    f"{BASE}/personal/mortgage/education/owning-a-home/selling-a-house-as-is",
    f"{BASE}/personal/mortgage/education/owning-a-home/life-after-mortgage-is-paid-off",
    f"{BASE}/personal/mortgage/education/owning-a-home/how-to-find-your-property-line",
    f"{BASE}/personal/mortgage/education/owning-a-home/zoning",
    # ── MORTGAGE / managing-your-mortgage ──
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/what-is-a-mortgage",
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/deed-of-trust-vs-mortgage",
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/refinance-adjustable-rate-mortgage",
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/escrow-refund",
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/how-to-change-a-name-on-a-mortgage",
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/pmi-removal-chase-owned-loan",
    f"{BASE}/personal/mortgage/education/managing-your-mortgage/paying-property-taxes-separate-of-escrow",
    f"{BASE}/personal/mortgage/education/financing-a-home/how-much-money-do-you-need-to-buy-a-home",
]

# Deduplicate
ALL_ARTICLE_URLS = list(dict.fromkeys(ALL_ARTICLE_URLS))


def get_existing_urls():
    """Load existing document URLs from documents.json."""
    docs_path = Path(__file__).parent.parent / "data" / "documents.json"
    with open(docs_path) as f:
        docs = json.load(f)
    return {d["url"].rstrip("/") for d in docs}


def find_missing_urls():
    """Find URLs that are in the master list but not in documents.json."""
    existing = get_existing_urls()
    missing = [url for url in ALL_ARTICLE_URLS if url.rstrip("/") not in existing]
    return missing


def map_category(url: str) -> str:
    """Map URL to category name matching existing documents.json format."""
    if "/credit-cards/" in url:
        return "credit-cards"
    elif "/banking/" in url:
        return "banking"
    elif "/mortgage/" in url:
        return "mortgage"
    elif "/auto/" in url:
        return "auto"
    return "unknown"


async def scrape_missing():
    """Scrape all missing articles and save to a separate file."""
    missing_urls = find_missing_urls()

    if not missing_urls:
        print("No missing articles found! Corpus is complete.")
        return

    print(f"Found {len(missing_urls)} missing articles to scrape.")
    print(f"Missing by category:")
    from collections import Counter
    cats = Counter(map_category(u) for u in missing_urls)
    for cat, count in sorted(cats.items()):
        print(f"  {cat}: {count}")
    print()

    # Crawl missing articles
    output_path = Path(__file__).parent.parent / "data" / "new_articles_raw.json"
    crawler = ChaseEducationCrawler(
        output_path=str(output_path),
        min_body_length=200  # Some articles might be shorter
    )

    await crawler.crawl(specific_urls=missing_urls)
    crawler.save_articles()

    print(f"\nRaw articles saved to {output_path}")
    print(f"Successfully scraped: {len(crawler.articles)} / {len(missing_urls)}")

    # Show which URLs failed
    scraped_urls = {a["url"].rstrip("/") for a in crawler.articles}
    failed = [u for u in missing_urls if u.rstrip("/") not in scraped_urls]
    if failed:
        print(f"\nFailed to scrape ({len(failed)}):")
        for u in failed:
            print(f"  {u}")


async def merge_into_documents():
    """Merge new articles into documents.json with proper doc_ids."""
    raw_path = Path(__file__).parent.parent / "data" / "new_articles_raw.json"
    docs_path = Path(__file__).parent.parent / "data" / "documents.json"

    if not raw_path.exists():
        print("No new_articles_raw.json found. Run scrape first.")
        return

    with open(raw_path) as f:
        new_articles = json.load(f)

    with open(docs_path) as f:
        existing_docs = json.load(f)

    existing_urls = {d["url"].rstrip("/") for d in existing_docs}
    next_id = len(existing_docs)

    added = 0
    for article in new_articles:
        url = article["url"].rstrip("/")
        if url in existing_urls:
            continue

        category = map_category(url)
        text = article.get("body", "")

        if not text or len(text) < 100:
            print(f"  Skipping (too short): {article.get('title', url)}")
            continue

        doc = {
            "doc_id": f"doc_{next_id:03d}",
            "url": url,
            "title": article["title"],
            "category": category,
            "preview": text[:200],
            "text": text,
            "char_count": len(text),
            "chunk_count": 0  # Will be set by build_v3_chunks.py
        }

        existing_docs.append(doc)
        existing_urls.add(url)
        next_id += 1
        added += 1

    if added:
        # Backup original
        backup_path = docs_path.with_suffix(".json.bak")
        with open(docs_path) as f:
            backup_data = f.read()
        with open(backup_path, "w") as f:
            f.write(backup_data)
        print(f"Backed up original to {backup_path}")

        # Write merged
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(existing_docs, f, indent=2, ensure_ascii=False)
        print(f"Merged {added} new articles into {docs_path}")
        print(f"Total documents: {len(existing_docs)}")
    else:
        print("No new articles to merge.")

    # Category breakdown
    from collections import Counter
    cats = Counter(d["category"] for d in existing_docs)
    print(f"\nDocuments by category:")
    for cat, count in sorted(cats.items()):
        print(f"  {cat}: {count}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--merge":
        print("Merging new articles into documents.json...")
        asyncio.run(merge_into_documents())
    else:
        print("Scraping missing articles...")
        asyncio.run(scrape_missing())
        print("\nTo merge into documents.json, run:")
        print("  python scripts/scrape_missing_articles.py --merge")
