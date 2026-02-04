"""
Curated news ingestion with smart filtering.
Focuses on quality over quantity - targets ~100 high-quality, relevant articles.
"""

import json
import os
import requests
from datetime import datetime, timedelta
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import shutil
from sentiment_scorer import SentimentScorer
from sector_classifier import SectorClassifier
from difflib import SequenceMatcher
from collections import Counter

# ============================================================================
# CONFIGURATION
# ============================================================================

FINNHUB_API_KEY = "d5pr669r01qq2b68s4cgd5pr669r01qq2b68s4d0"
FINNHUB_BASE_URL = "https://finnhub.io/api/v1"

OUTPUT_ARTICLES_FILE = "data/articles.json"
VECTORSTORE_DIR = "data/vectorstore"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Target article count
TARGET_ARTICLE_COUNT = 100

# ============================================================================
# TIER 1 SOURCES (Premium Quality Only)
# ============================================================================

TIER_1_SOURCES = {
    # Financial News Gold Standard
    "Bloomberg", "Reuters", "Financial Times", "The Wall Street Journal", "WSJ",

    # Market Analysis
    "MarketWatch", "Seeking Alpha", "Barron's", "Barchart.com",

    # Business News
    "CNBC", "Forbes", "Business Insider",

    # Quality Broadcast
    "NPR", "BBC News",

    # Tech/Analysis
    "Investopedia", "TheStreet", "MarketBeat"
}

# ============================================================================
# PRIORITY TICKERS & TOPICS
# ============================================================================

PRIORITY_TICKERS = {
    'Tech': ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META', 'AMZN', 'TSLA', 'AMD', 'INTC'],
    'Finance': ['JPM', 'BAC', 'GS', 'MS', 'V', 'MA', 'WFC', 'C'],
    'Healthcare': ['UNH', 'JNJ', 'PFE', 'LLY', 'ABBV', 'TMO'],
    'Energy': ['XOM', 'CVX', 'COP', 'SLB'],
    'Consumer': ['WMT', 'HD', 'MCD', 'NKE', 'SBUX', 'COST']
}

PRIORITY_TOPICS = [
    'federal reserve', 'interest rate', 'inflation', 'fed', 'jerome powell',
    'earnings', 'market', 'stock market', 's&p 500', 'nasdaq', 'dow jones',
    'gdp', 'employment', 'unemployment', 'jobs report', 'payroll',
    'recession', 'economy', 'economic', 'growth', 'treasury',
    'wall street', 'investor', 'analyst', 'outlook'
]

# Sector quotas for balanced coverage
SECTOR_QUOTAS = {
    'Technology': 25,
    'Financial': 25,
    'Healthcare': 12,
    'Energy': 8,
    'Consumer': 10,
    'General Market': 20
}

# ============================================================================
# QUALITY FILTERING FUNCTIONS
# ============================================================================

# Blocklist of low-quality sources (instead of whitelist)
BLOCKLIST_SOURCES = {
    'PR Newswire', 'Business Wire', 'GlobeNewswire', 'Newsfile',
    'AccessWire', 'PRWeb', 'Benzinga', 'Zacks',  # Often press releases
    'Yahoo Finance', 'Yahoo',  # Aggregator, not original
}


def is_blocked_source(source_name: str) -> bool:
    """Check if source is in blocklist"""
    return source_name in BLOCKLIST_SOURCES


def is_high_quality_article(article: dict, debug=False) -> bool:
    """
    Multi-criteria quality check:
    1. Sufficient length (min 100 chars - REDUCED from 200)
    2. Meaningful title (min 15 chars - REDUCED from 20)
    3. Not promotional/sponsored
    4. Not too old (last 90 days - INCREASED from 60)
    5. Not in blocklist
    """
    content = article.get('content', '') or article.get('summary', '')
    title = article.get('title', '') or article.get('headline', '')
    source = article.get('source', '')

    # Must NOT be in blocklist
    if is_blocked_source(source):
        if debug: print(f"  FILTERED: Blocklist - {source}")
        return False

    # Length check - RELAXED to 100 chars
    if len(content) < 100:
        if debug: print(f"  FILTERED: Too short ({len(content)} chars) - {title[:50]}")
        return False

    # Title check - RELAXED to 15 chars
    if len(title) < 15:
        if debug: print(f"  FILTERED: Title too short ({len(title)} chars)")
        return False

    # Promotional content check
    spam_keywords = ['sponsored', 'advertisement', 'promoted', 'partner content', 'press release']
    text_lower = (title + content).lower()
    if any(kw in text_lower for kw in spam_keywords):
        if debug: print(f"  FILTERED: Spam keyword - {title[:50]}")
        return False

    # Recency check - RELAXED to 90 days
    published_date = article.get('published_date', '')
    if published_date:
        try:
            pub_datetime = datetime.fromisoformat(published_date.replace('Z', '+00:00'))
            days_old = (datetime.now(pub_datetime.tzinfo) - pub_datetime).days
            if days_old > 90:
                if debug: print(f"  FILTERED: Too old ({days_old} days) - {title[:50]}")
                return False
        except:
            pass  # If date parsing fails, don't filter out

    return True


def is_relevant_article(article: dict) -> bool:
    """
    Check if article covers priority topics or entities.
    Must be about major companies, economic indicators, or market movements.
    """
    text = (article.get('title', '') + ' ' + article.get('content', '')).lower()

    # Check for priority tickers
    for ticker_list in PRIORITY_TICKERS.values():
        if any(ticker.lower() in text for ticker in ticker_list):
            return True

    # Check for priority topics
    if any(topic in text for topic in PRIORITY_TOPICS):
        return True

    return False


def calculate_quality_score(article: dict) -> float:
    """
    Calculate quality score for ranking articles.
    Higher score = better quality.
    """
    score = 0.0

    # Recency bonus (newer = better)
    published_date = article.get('published_date', '')
    if published_date:
        try:
            pub_datetime = datetime.fromisoformat(published_date.replace('Z', '+00:00'))
            days_old = (datetime.now(pub_datetime.tzinfo) - pub_datetime).days
            # Exponential decay: recent articles get high scores
            score += max(0, 100 - days_old * 2)
        except:
            score += 20  # Default if date parsing fails

    # Content length bonus (longer = more substantial, up to a point)
    content_length = len(article.get('content', ''))
    score += min(50, content_length / 20)  # Max 50 points

    # Source tier bonus
    source = article.get('source', '')
    premium_sources = ["Bloomberg", "Reuters", "Financial Times", "WSJ", "The Wall Street Journal"]
    if source in premium_sources:
        score += 30
    elif source in TIER_1_SOURCES:
        score += 15
    # Penalty for blocklisted sources (shouldn't happen after filtering, but just in case)
    elif is_blocked_source(source):
        score -= 50

    # Priority topic bonus
    text = (article.get('title', '') + ' ' + article.get('content', '')).lower()
    high_priority = ['federal reserve', 'fed', 'earnings', 'inflation']
    if any(topic in text for topic in high_priority):
        score += 20

    return score


def deduplicate_by_title(articles: list[dict]) -> list[dict]:
    """
    Remove duplicate articles based on title similarity.
    Keep the highest quality version of similar articles.
    """
    unique_articles = []
    seen_titles = []

    # Sort by quality score first
    sorted_articles = sorted(articles, key=calculate_quality_score, reverse=True)

    for article in sorted_articles:
        title = article.get('title', '').lower().strip()

        # Check title similarity with existing articles
        is_duplicate = False
        for seen_title in seen_titles:
            similarity = SequenceMatcher(None, title, seen_title).ratio()
            if similarity > 0.75:  # 75% similar = duplicate
                is_duplicate = True
                break

        if not is_duplicate and title:
            unique_articles.append(article)
            seen_titles.append(title)

    return unique_articles


def select_diverse_articles(articles: list[dict], sector_classifier, target_count: int = 100) -> list[dict]:
    """
    Select articles with balanced sector coverage according to quotas.
    """
    selected = []
    sector_counts = {sector: 0 for sector in SECTOR_QUOTAS}

    # Sort by quality score
    sorted_articles = sorted(articles, key=calculate_quality_score, reverse=True)

    for article in sorted_articles:
        # Classify sector
        sector = sector_classifier.classify_article(article)

        # Add if quota not reached
        if sector in sector_counts and sector_counts[sector] < SECTOR_QUOTAS.get(sector, 0):
            selected.append(article)
            sector_counts[sector] += 1

        # Stop when we hit target
        if len(selected) >= target_count:
            break

    print(f"\nFinal sector distribution:")
    for sector, count in sector_counts.items():
        quota = SECTOR_QUOTAS.get(sector, 0)
        print(f"  {sector}: {count}/{quota}")

    return selected


# ============================================================================
# FINNHUB API FUNCTIONS
# ============================================================================

def fetch_finnhub_general_news(days_back: int = 7) -> list[dict]:
    """Fetch general market news from Finnhub."""
    url = f"{FINNHUB_BASE_URL}/news"
    params = {"category": "general", "token": FINNHUB_API_KEY}

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error fetching general news: {e}")
        return []


def fetch_finnhub_company_news(symbol: str, days_back: int = 14) -> list[dict]:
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
        return response.json()
    except Exception as e:
        print(f"Error fetching news for {symbol}: {e}")
        return []


def process_finnhub_articles(raw_articles: list[dict]) -> list[dict]:
    """Convert Finnhub articles to standard format."""
    processed = []
    seen_urls = set()

    for article in raw_articles:
        url = article.get("url", "")

        if not url or url in seen_urls:
            continue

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
            "data_source": "finnhub"
        })

    return processed


def fetch_all_articles() -> list[dict]:
    """Fetch articles from Finnhub API for priority tickers."""
    print("\n" + "=" * 50)
    print("FETCHING ARTICLES FROM FINNHUB")
    print("=" * 50)

    all_articles = []

    # Fetch general market news
    print("\nFetching general market news...")
    general = fetch_finnhub_general_news(days_back=7)
    all_articles.extend(general)
    print(f"  General news: {len(general)} articles")

    # Fetch company-specific news for ALL priority tickers
    all_tickers = []
    for ticker_list in PRIORITY_TICKERS.values():
        all_tickers.extend(ticker_list)

    print(f"\nFetching news for {len(all_tickers)} priority tickers...")
    for ticker in all_tickers:
        company_articles = fetch_finnhub_company_news(ticker, days_back=14)
        all_articles.extend(company_articles)
        print(f"  {ticker}: {len(company_articles)} articles")

    # Process to standard format
    processed = process_finnhub_articles(all_articles)
    print(f"\nTotal raw articles: {len(processed)}")

    return processed


# ============================================================================
# SMART FILTERING PIPELINE
# ============================================================================

def apply_smart_filters(articles: list[dict]) -> list[dict]:
    """
    Apply multi-stage filtering to get high-quality, relevant articles.

    Pipeline:
    1. Quality filter (Tier 1 sources, length, recency)
    2. Relevance filter (priority topics/tickers)
    3. Deduplication (similar titles)
    4. Diversity selection (balanced sectors)
    """
    print("\n" + "=" * 50)
    print("SMART FILTERING PIPELINE")
    print("=" * 50)

    print(f"\nStage 1: Quality filter...")
    print(f"  Input: {len(articles)} articles")
    quality_articles = [a for a in articles if is_high_quality_article(a)]
    print(f"  Output: {len(quality_articles)} articles (min 100 chars, 15+ char title, <90 days old, not blocklisted)")

    print(f"\nStage 2: Relevance filter...")
    relevant_articles = [a for a in quality_articles if is_relevant_article(a)]
    print(f"  Output: {len(relevant_articles)} articles (priority topics/tickers)")

    print(f"\nStage 3: Deduplication...")
    unique_articles = deduplicate_by_title(relevant_articles)
    print(f"  Output: {len(unique_articles)} unique articles")

    print(f"\nStage 4: Diversity selection...")
    sector_classifier = SectorClassifier()
    selected_articles = select_diverse_articles(unique_articles, sector_classifier, TARGET_ARTICLE_COUNT)
    print(f"  Output: {len(selected_articles)} articles (balanced across sectors)")

    return selected_articles


# ============================================================================
# ENRICHMENT & VECTORSTORE
# ============================================================================

def enrich_articles(articles: list[dict]) -> list[dict]:
    """Add sentiment and sector metadata."""
    print("\n" + "=" * 50)
    print("ENRICHING ARTICLES")
    print("=" * 50)

    scorer = SentimentScorer()
    classifier = SectorClassifier()

    enriched = []
    for i, article in enumerate(articles):
        full_text = f"{article.get('title', '')} {article.get('content', '')}"

        sentiment = scorer.score_article(full_text)
        sector = classifier.classify_article(article)

        enriched_article = article.copy()
        enriched_article.update({
            'sentiment_label': sentiment['label'],
            'sentiment_score': sentiment['score'],
            'sentiment_positive': sentiment['positive'],
            'sentiment_negative': sentiment['negative'],
            'sentiment_neutral': sentiment['neutral'],
            'sector': sector
        })

        enriched.append(enriched_article)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(articles)}...")

    # Summary
    sentiment_dist = Counter(a['sentiment_label'] for a in enriched)
    sector_dist = Counter(a['sector'] for a in enriched)

    print(f"\nSentiment: {dict(sentiment_dist)}")
    print(f"Sectors: {dict(sector_dist)}")

    return enriched


def chunk_and_build_vectorstore(articles: list[dict]):
    """Chunk articles and build vectorstore."""
    print("\n" + "=" * 50)
    print("BUILDING VECTORSTORE")
    print("=" * 50)

    # Chunk articles
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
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
                "sentiment_label": article.get("sentiment_label", "neutral"),
                "sentiment_score": article.get("sentiment_score", 0.0),
                "sentiment_positive": article.get("sentiment_positive", 0.0),
                "sentiment_negative": article.get("sentiment_negative", 0.0),
                "sentiment_neutral": article.get("sentiment_neutral", 0.0),
                "sector": article.get("sector", "General Market")
            })

    print(f"Created {len(chunks)} chunks from {len(articles)} articles")

    # Rebuild vectorstore
    if os.path.exists(VECTORSTORE_DIR):
        shutil.rmtree(VECTORSTORE_DIR)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=VECTORSTORE_DIR
    )

    print(f"Vectorstore saved to {VECTORSTORE_DIR}")
    return vectorstore


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("CURATED NEWS INGESTION")
    print(f"Target: {TARGET_ARTICLE_COUNT} high-quality articles")
    print("=" * 60)

    # 1. Fetch articles
    raw_articles = fetch_all_articles()

    # 2. Smart filtering
    filtered_articles = apply_smart_filters(raw_articles)

    # 3. Enrich with sentiment & sector
    enriched_articles = enrich_articles(filtered_articles)

    # 4. Save
    os.makedirs(os.path.dirname(OUTPUT_ARTICLES_FILE), exist_ok=True)
    with open(OUTPUT_ARTICLES_FILE, "w", encoding="utf-8") as f:
        json.dump(enriched_articles, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(enriched_articles)} articles to {OUTPUT_ARTICLES_FILE}")

    # 5. Build vectorstore
    vectorstore = chunk_and_build_vectorstore(enriched_articles)

    # 6. Test
    print("\n" + "=" * 50)
    print("TESTING")
    print("=" * 50)
    results = vectorstore.similarity_search("What is the Fed doing about inflation?", k=3)
    print(f"Test query results:")
    for i, r in enumerate(results):
        print(f"  {i+1}. [{r.metadata['sector']}] {r.metadata['title'][:60]}...")

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()