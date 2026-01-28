"""
Hybrid news ingestion: Finnhub API + filtered NewsAPI data.
Fetches reputable financial news and rebuilds the vectorstore.
"""

import json
import os
import requests
from datetime import datetime, timedelta
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import shutil

# ============================================================================
# CONFIGURATION
# ============================================================================

FINNHUB_API_KEY = "d5pr669r01qq2b68s4cgd5pr669r01qq2b68s4d0"
FINNHUB_BASE_URL = "https://finnhub.io/api/v1"

# Existing data paths
EXISTING_ARTICLES_FILE = "data/articles.json"
OUTPUT_ARTICLES_FILE = "data/articles.json"
VECTORSTORE_DIR = "data/vectorstore"

# Vectorstore settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Major tickers to fetch company-specific news for
MAJOR_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM", "V", "UNH"]

# Reputable sources to KEEP (no blogs)
REPUTABLE_SOURCES = {
    # Major news outlets
    "Reuters", "Bloomberg", "CNBC", "MarketWatch", "The Wall Street Journal",
    "Financial Times", "Barron's", "Forbes", "Business Insider",
    # Broadcast news
    "ABC News", "CBS News", "NBC News", "BBC News", "NPR", "CNN",
    "Al Jazeera English", "CBC News",
    # Major newspapers
    "The New York Times", "The Washington Post", "USA Today", "The Guardian",
    "Los Angeles Times", "San Francisco Chronicle",
    # Quality magazines/analysis
    "The Atlantic", "The New Yorker", "The Economist", "Vox", "Salon",
    "Project Syndicate",
    # Financial-focused
    "Investopedia", "TheStreet", "Seeking Alpha", "SeekingAlpha", "Barchart.com",
    "MarketBeat", "24/7 Wall St.",
    # Regional/International quality
    "The Times of India", "The Indian Express", "nj.com",
    # Finnhub source names (different from NewsAPI)
    "Yahoo",  # Yahoo Finance via Finnhub (not Yahoo Entertainment)
    "DowJones",  # WSJ/Dow Jones via Finnhub
}

# Sources to explicitly EXCLUDE (blogs, entertainment, gaming, tech blogs)
EXCLUDED_SOURCES = {
    "Yahoo Entertainment", "Kotaku", "IGN", "Windows Central", "Gizmodo.com",
    "The Verge", "Hackaday", "Slashdot.org", "Android Central", "Jalopnik",
    "Popular Science", "Science Daily", "Deadline",
    # Personal blogs
    "Seths.blog", "Jbecker.dev", "Ritholtz.com", "Platformonomics.com",
    "Nakedcapitalism.com", "Naturalnews.com", "Memeorandum.com",
    "Nicolasbustamante.com", "Willhbr.net", "Guessingheadlights.com",
    "Bringatrailer.com", "Levernews.com", "Thedailyupside.com",
    "Biztoc.com", "Nrn.com",
    # Crypto-focused (optional, remove if you want crypto)
    "Cryptonews", "Dlnews.com", "Coinspeaker",
    # Propaganda
    "RT", "Daily Signal",
    # Aggregators
    "Internazionale.it",
}


# ============================================================================
# FINNHUB FUNCTIONS
# ============================================================================

def fetch_finnhub_general_news() -> list[dict]:
    """Fetch general market news from Finnhub."""
    url = f"{FINNHUB_BASE_URL}/news"
    params = {
        "category": "general",
        "token": FINNHUB_API_KEY
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        articles = response.json()
        print(f"Finnhub general news: {len(articles)} articles")
        return articles
    except Exception as e:
        print(f"Error fetching Finnhub general news: {e}")
        return []


def fetch_finnhub_company_news(symbol: str, days_back: int = 7) -> list[dict]:
    """Fetch company-specific news from Finnhub."""
    url = f"{FINNHUB_BASE_URL}/company-news"

    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    params = {
        "symbol": symbol,
        "from": from_date,
        "to": to_date,
        "token": FINNHUB_API_KEY
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        articles = response.json()
        return articles
    except Exception as e:
        print(f"Error fetching news for {symbol}: {e}")
        return []


def process_finnhub_articles(raw_articles: list[dict]) -> list[dict]:
    """Convert Finnhub articles to our standard format."""
    processed = []
    seen_urls = set()

    for article in raw_articles:
        url = article.get("url", "")

        if not url or url in seen_urls:
            continue

        # Skip if no meaningful content
        summary = article.get("summary", "")
        headline = article.get("headline", "")
        if not summary or len(summary) < 50:
            continue

        seen_urls.add(url)

        # Convert Unix timestamp to ISO format
        timestamp = article.get("datetime", 0)
        if timestamp:
            published_date = datetime.fromtimestamp(timestamp).isoformat()
        else:
            published_date = ""

        processed.append({
            "title": headline,
            "source": article.get("source", "Unknown"),
            "published_date": published_date,
            "url": url,
            "content": summary,
            "description": summary[:200] if summary else "",
            "data_source": "finnhub"
        })

    return processed


def fetch_all_finnhub_news() -> list[dict]:
    """Fetch news from Finnhub (general + company-specific)."""
    print("\n" + "=" * 50)
    print("FETCHING FROM FINNHUB API")
    print("=" * 50)

    all_articles = []

    # Fetch general market news
    general = fetch_finnhub_general_news()
    all_articles.extend(general)

    # Fetch company-specific news for major tickers
    print(f"\nFetching company news for {len(MAJOR_TICKERS)} tickers...")
    for ticker in MAJOR_TICKERS:
        company_articles = fetch_finnhub_company_news(ticker)
        all_articles.extend(company_articles)
        print(f"  {ticker}: {len(company_articles)} articles")

    # Process to standard format
    processed = process_finnhub_articles(all_articles)
    print(f"\nFinnhub total: {len(processed)} unique articles after processing")

    return processed


# ============================================================================
# NEWSAPI FILTERING
# ============================================================================

def load_existing_articles(filepath: str) -> list[dict]:
    """Load existing articles from JSON file."""
    if not os.path.exists(filepath):
        print(f"No existing articles file found at {filepath}")
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"Loaded {len(articles)} existing articles")
    return articles


def filter_reputable_sources(articles: list[dict]) -> list[dict]:
    """Filter articles to keep only reputable sources."""
    print("\n" + "=" * 50)
    print("FILTERING EXISTING NEWSAPI DATA")
    print("=" * 50)

    filtered = []
    removed_counts = {}

    for article in articles:
        source = article.get("source", "Unknown")

        # Check if source is in exclusion list
        if source in EXCLUDED_SOURCES:
            removed_counts[source] = removed_counts.get(source, 0) + 1
            continue

        # Check if source is reputable (or if we don't recognize it, keep it if it looks legit)
        if source in REPUTABLE_SOURCES:
            article["data_source"] = "newsapi"
            filtered.append(article)
        else:
            # Unknown source - exclude by default (safer for quality)
            removed_counts[source] = removed_counts.get(source, 0) + 1

    print(f"\nKept: {len(filtered)} articles from reputable sources")
    print(f"Removed: {len(articles) - len(filtered)} articles")

    if removed_counts:
        print("\nRemoved sources:")
        for source, count in sorted(removed_counts.items(), key=lambda x: -x[1]):
            print(f"  - {source}: {count}")

    return filtered


# ============================================================================
# MERGE & DEDUPLICATE
# ============================================================================

def merge_and_deduplicate(finnhub_articles: list[dict], newsapi_articles: list[dict]) -> list[dict]:
    """Merge articles from both sources, removing duplicates."""
    print("\n" + "=" * 50)
    print("MERGING DATASETS")
    print("=" * 50)

    merged = []
    seen_urls = set()
    seen_titles = set()

    # Add Finnhub first (higher quality)
    for article in finnhub_articles:
        url = article.get("url", "")
        title = article.get("title", "").lower().strip()

        if url and url not in seen_urls:
            seen_urls.add(url)
            seen_titles.add(title)
            merged.append(article)

    finnhub_count = len(merged)

    # Add NewsAPI articles that aren't duplicates
    for article in newsapi_articles:
        url = article.get("url", "")
        title = article.get("title", "").lower().strip()

        # Skip if URL or very similar title already exists
        if url in seen_urls:
            continue
        if title in seen_titles:
            continue

        seen_urls.add(url)
        seen_titles.add(title)
        merged.append(article)

    newsapi_count = len(merged) - finnhub_count

    print(f"Finnhub articles: {finnhub_count}")
    print(f"NewsAPI articles: {newsapi_count}")
    print(f"Total merged: {len(merged)}")

    return merged


# ============================================================================
# VECTORSTORE BUILDING
# ============================================================================

def chunk_articles(articles: list[dict]) -> tuple[list[str], list[dict]]:
    """Split articles into chunks with metadata."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    chunks = []
    metadatas = []

    for article in articles:
        full_text = f"{article['title']}\n\n{article['content']}"
        article_chunks = text_splitter.split_text(full_text)

        for i, chunk in enumerate(article_chunks):
            chunks.append(chunk)
            metadatas.append({
                "title": article["title"],
                "source": article["source"],
                "published_date": article.get("published_date", ""),
                "url": article["url"],
                "chunk_index": i,
                "data_source": article.get("data_source", "unknown")
            })

    print(f"Created {len(chunks)} chunks from {len(articles)} articles")
    return chunks, metadatas


def rebuild_vectorstore(chunks: list[str], metadatas: list[dict]) -> Chroma:
    """Rebuild the ChromaDB vector store."""
    print("\n" + "=" * 50)
    print("REBUILDING VECTORSTORE")
    print("=" * 50)

    # Remove old vectorstore
    if os.path.exists(VECTORSTORE_DIR):
        print(f"Removing old vectorstore at {VECTORSTORE_DIR}...")
        shutil.rmtree(VECTORSTORE_DIR)

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    os.makedirs(VECTORSTORE_DIR, exist_ok=True)

    print("Creating vector store (this may take a moment)...")
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=VECTORSTORE_DIR
    )

    print(f"Vector store saved to {VECTORSTORE_DIR}")
    return vectorstore


# ============================================================================
# MAIN
# ============================================================================

def print_source_distribution(articles: list[dict]):
    """Print the source distribution of articles."""
    from collections import Counter

    print("\n" + "=" * 50)
    print("FINAL SOURCE DISTRIBUTION")
    print("=" * 50)

    sources = Counter(a.get("source", "Unknown") for a in articles)
    data_sources = Counter(a.get("data_source", "unknown") for a in articles)

    print(f"\nBy data source:")
    for ds, count in data_sources.most_common():
        print(f"  {ds}: {count}")

    print(f"\nBy news outlet (top 20):")
    for source, count in sources.most_common(20):
        print(f"  {source}: {count}")


def main():
    """Main function for hybrid ingestion."""
    print("=" * 60)
    print("HYBRID NEWS INGESTION")
    print("Finnhub API + Filtered NewsAPI")
    print("=" * 60)

    # 1. Fetch from Finnhub
    finnhub_articles = fetch_all_finnhub_news()

    # 2. Load and filter existing NewsAPI data
    existing_articles = load_existing_articles(EXISTING_ARTICLES_FILE)
    filtered_newsapi = filter_reputable_sources(existing_articles)

    # 3. Merge and deduplicate
    merged_articles = merge_and_deduplicate(finnhub_articles, filtered_newsapi)

    # 4. Show distribution
    print_source_distribution(merged_articles)

    # 5. Save merged articles
    print(f"\nSaving {len(merged_articles)} articles to {OUTPUT_ARTICLES_FILE}...")
    os.makedirs(os.path.dirname(OUTPUT_ARTICLES_FILE), exist_ok=True)
    with open(OUTPUT_ARTICLES_FILE, "w", encoding="utf-8") as f:
        json.dump(merged_articles, f, indent=2, ensure_ascii=False)

    # 6. Chunk articles
    chunks, metadatas = chunk_articles(merged_articles)

    # 7. Rebuild vectorstore
    vectorstore = rebuild_vectorstore(chunks, metadatas)

    # 8. Quick test
    print("\n" + "=" * 50)
    print("TESTING RETRIEVAL")
    print("=" * 50)
    results = vectorstore.similarity_search("Federal Reserve interest rates", k=3)
    print(f"Test query: 'Federal Reserve interest rates'")
    print(f"Found {len(results)} relevant chunks:")
    for i, r in enumerate(results):
        print(f"  {i+1}. {r.metadata['source']}: {r.metadata['title'][:50]}...")

    print("\n" + "=" * 60)
    print("DONE! Hybrid ingestion complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
