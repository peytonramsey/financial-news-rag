# Curated news ingestion with smart filtering

import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime, timedelta
from difflib import SequenceMatcher

import requests

# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

# pyrefly: ignore [missing-import]
from langchain_community.embeddings import HuggingFaceEmbeddings

# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import Chroma

# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config_loader import get_config
from sector_classifier import SectorClassifier
from sentiment_scorer import SentimentScorer

# Load environment variables and config
load_dotenv()
config = get_config()

# Configuration

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
FINNHUB_BASE_URL = config.get('api', 'finnhub_base_url')

OUTPUT_ARTICLES_FILE = config.get('paths', 'articles_file')
VECTORSTORE_DIR = config.get('paths', 'vectorstore_dir')

CHUNK_SIZE = config.get('chunking', 'chunk_size')
CHUNK_OVERLAP = config.get('chunking', 'chunk_overlap')

TARGET_ARTICLE_COUNT = config.get('news_fetching', 'target_article_count')

# Tier 1 sources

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

# Priority tickers and topics

PRIORITY_TICKERS = {
    'Tech': ['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META', 'AMZN', 'TSLA', 'AMD', 'INTC'],
    'Finance': ['JPM', 'BAC', 'GS', 'MS', 'V', 'MA', 'WFC', 'C'],
    'Healthcare': ['UNH', 'JNJ', 'PFE', 'LLY', 'ABBV', 'TMO'],
    'Energy': ['XOM', 'CVX', 'COP', 'SLB'],
    'Consumer': ['WMT', 'HD', 'MCD', 'NKE', 'SBUX', 'COST']
}

SECTOR_QUOTAS = config.get('sector_quotas')
PRIORITY_TOPICS = config.get('high_priority_topics')

# Scoring weights
MAX_RECENCY_SCORE = config.get('filtering', 'max_recency_score')
RECENCY_WEIGHT = config.get('filtering', 'recency_weight')
MAX_CONTENT_SCORE = config.get('filtering', 'max_content_length_score')
CONTENT_DIVISOR = config.get('filtering', 'content_length_divisor')
PREMIUM_BONUS = config.get('filtering', 'premium_source_bonus')
TIER1_BONUS = config.get('filtering', 'tier1_source_bonus')
BLOCKLIST_PENALTY = config.get('filtering', 'blocklist_penalty')
PRIORITY_BONUS = config.get('filtering', 'priority_topic_bonus')
PREMIUM_SOURCES = config.get('premium_sources')
HIGH_PRIORITY_TOPICS = config.get('high_priority_topics')
TITLE_SIMILARITY_THRESHOLD = config.get('filtering', 'title_similarity_threshold')

# Quality filtering functions

# Blocklist of low-quality sources
BLOCKLIST_SOURCES = {
    'PR Newswire', 'Business Wire', 'GlobeNewswire', 'Newsfile',
    'AccessWire', 'PRWeb', 'Benzinga', 'Zacks',  # Often press releases
    'Yahoo Finance', 'Yahoo',  # Aggregator, not original
}


def is_blocked_source(source_name):
    return source_name in BLOCKLIST_SOURCES


def is_high_quality_article(article, debug=False):
    """Multi-criteria quality check for articles."""
    content = article.get('content', '') or article.get('summary', '')
    title = article.get('title', '') or article.get('headline', '')
    source = article.get('source', '')

    min_content_length = config.get('filtering', 'min_content_length')
    min_title_length = config.get('filtering', 'min_title_length')
    max_age_days = config.get('filtering', 'max_article_age_days')
    spam_keywords = config.get('spam_keywords')

    # Must NOT be in blocklist
    if is_blocked_source(source):
        if debug:
            print(f"  FILTERED: Blocklist - {source}")
        return False

    # Length check
    if len(content) < min_content_length:
        if debug:
            print(f"  FILTERED: Too short ({len(content)} chars) - {title[:50]}")
        return False

    # Title check
    if len(title) < min_title_length:
        if debug:
            print(f"  FILTERED: Title too short ({len(title)} chars)")
        return False

    # Promotional content check
    text_lower = (title + content).lower()
    if any(kw in text_lower for kw in spam_keywords):
        if debug:
            print(f"  FILTERED: Spam keyword - {title[:50]}")
        return False

    # Recency check
    published_date = article.get('published_date', '')
    if published_date:
        try:
            pub_datetime = datetime.fromisoformat(published_date.replace('Z', '+00:00'))
            days_old = (datetime.now(pub_datetime.tzinfo) - pub_datetime).days
            if days_old > max_age_days:
                if debug:
                    print(f"  FILTERED: Too old ({days_old} days) - {title[:50]}")
                return False
        except Exception:
            pass  # If date parsing fails, don't filter out

    return True


def is_relevant_article(article):
    """Check if article covers priority topics or entities."""
    text = (article.get('title', '') + ' ' + article.get('content', '')).lower()

    # Check for priority tickers. Word-boundary match: several priority
    # tickers are 1-2 letters (e.g. "C", "V", "MA") and would otherwise match
    # inside ordinary words like "contest" or "small".
    for ticker_list in PRIORITY_TICKERS.values():
        if any(re.search(rf'\b{re.escape(ticker.lower())}\b', text) for ticker in ticker_list):
            return True

    # Check for priority topics
    if any(topic in text for topic in PRIORITY_TOPICS):
        return True

    return False


def calculate_quality_score(article):
    """Calculate quality score for ranking articles."""
    score = 0.0

    # Recency bonus (newer = better)
    published_date = article.get('published_date', '')
    if published_date:
        try:
            pub_datetime = datetime.fromisoformat(published_date.replace('Z', '+00:00'))
            days_old = (datetime.now(pub_datetime.tzinfo) - pub_datetime).days
            score += max(0, MAX_RECENCY_SCORE - days_old * RECENCY_WEIGHT)
        except Exception:
            score += 20  # Default if date parsing fails

    # Content length bonus (longer = more substantial, up to a point)
    content_length = len(article.get('content', ''))
    score += min(MAX_CONTENT_SCORE, content_length / CONTENT_DIVISOR)

    # Source tier bonus
    source = article.get('source', '')
    if source in PREMIUM_SOURCES:
        score += PREMIUM_BONUS
    elif source in TIER_1_SOURCES:
        score += TIER1_BONUS
    elif is_blocked_source(source):
        score -= BLOCKLIST_PENALTY

    # Priority topic bonus
    text = (article.get('title', '') + ' ' + article.get('content', '')).lower()
    if any(topic in text for topic in HIGH_PRIORITY_TOPICS):
        score += PRIORITY_BONUS

    return score


def deduplicate_by_title(articles):
    """Remove duplicate articles based on title similarity."""
    unique_articles = []
    seen_titles_exact = set()
    seen_titles_fuzzy = []

    # Sort by quality score first
    sorted_articles = sorted(articles, key=calculate_quality_score, reverse=True)

    for article in sorted_articles:
        title = article.get('title', '').lower().strip()
        if not title:
            continue

        # Fast exact match check
        if title in seen_titles_exact:
            continue

        # Fuzzy match check for similar titles
        is_duplicate = False
        for seen_title in seen_titles_fuzzy:
            # Skip if length difference is too large
            if abs(len(title) - len(seen_title)) > len(title) * 0.3:
                continue

            similarity = SequenceMatcher(None, title, seen_title).ratio()
            if similarity > TITLE_SIMILARITY_THRESHOLD:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_articles.append(article)
            seen_titles_exact.add(title)
            seen_titles_fuzzy.append(title)

    return unique_articles


def select_diverse_articles(articles, sector_classifier, target_count=100):
    """Select articles with balanced sector coverage."""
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

    print("\nFinal sector distribution:")
    for sector, count in sector_counts.items():
        quota = SECTOR_QUOTAS.get(sector, 0)
        print(f"  {sector}: {count}/{quota}")

    return selected


# Finnhub API functions

def fetch_finnhub_general_news(days_back=7):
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


def fetch_finnhub_company_news(symbol, days_back=14):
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


def process_finnhub_articles(raw_articles):
    """Convert Finnhub articles to standard format."""
    processed = []
    seen_urls = set()

    for article in raw_articles:
        url = article.get("url", "")

        if not url or url in seen_urls:
            continue

        summary = article.get("summary", "")
        headline = article.get("headline", "")

        min_summary_length = config.get('filtering', 'min_summary_length')
        if not summary or len(summary) < min_summary_length:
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


def fetch_all_articles():
    """Fetch articles from Finnhub API for priority tickers."""
    print("\n" + "=" * 50)
    print("Fetching articles from Finnhub")
    print("=" * 50)

    all_articles = []

    # Fetch general market news
    general_days = config.get('news_fetching', 'general_news_days_back')
    company_days = config.get('news_fetching', 'company_news_days_back')

    print("\nFetching general market news...")
    general = fetch_finnhub_general_news(days_back=general_days)
    all_articles.extend(general)
    print(f"  General news: {len(general)} articles")

    # Fetch company-specific news for ALL priority tickers
    all_tickers = []
    for ticker_list in PRIORITY_TICKERS.values():
        all_tickers.extend(ticker_list)

    print(f"\nFetching news for {len(all_tickers)} priority tickers...")
    for ticker in all_tickers:
        company_articles = fetch_finnhub_company_news(ticker, days_back=company_days)
        all_articles.extend(company_articles)
        print(f"  {ticker}: {len(company_articles)} articles")

    # Process to standard format
    processed = process_finnhub_articles(all_articles)
    print(f"\nTotal raw articles: {len(processed)}")

    return processed


# Smart filtering

def apply_smart_filters(articles):
    """Apply multi-stage filtering to get high-quality, relevant articles."""
    print("\n" + "=" * 50)
    print("Smart filtering")
    print("=" * 50)

    print("\nQuality filter...")
    print(f"  Input: {len(articles)} articles")
    quality_articles = [a for a in articles if is_high_quality_article(a)]
    min_content = config.get('filtering', 'min_content_length')
    min_title = config.get('filtering', 'min_title_length')
    max_age = config.get('filtering', 'max_article_age_days')
    print(f"  Output: {len(quality_articles)} articles (min {min_content} chars, {min_title}+ char title, <{max_age} days old, not blocklisted)")

    print("\nRelevance filter...")
    relevant_articles = [a for a in quality_articles if is_relevant_article(a)]
    print(f"  Output: {len(relevant_articles)} articles (priority topics/tickers)")

    print("\nDeduplication...")
    unique_articles = deduplicate_by_title(relevant_articles)
    print(f"  Output: {len(unique_articles)} unique articles")

    print("\nDiversity selection...")
    sector_classifier = SectorClassifier()
    selected_articles = select_diverse_articles(unique_articles, sector_classifier, TARGET_ARTICLE_COUNT)
    print(f"  Output: {len(selected_articles)} articles (balanced across sectors)")

    return selected_articles


# Enrichment and vectorstore

def enrich_articles(articles):
    """Add sentiment and sector metadata."""
    print("\n" + "=" * 50)
    print("Enriching articles")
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


def build_chunks_and_metadata(articles, chunk_size=None, chunk_overlap=None):
    """Split articles into chunks and build the parallel metadata list.

    Pure function (no I/O, no model calls) so it can be unit tested without
    an embedding model or a running vectorstore.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or CHUNK_SIZE,
        chunk_overlap=chunk_overlap or CHUNK_OVERLAP
    )

    chunks = []
    metadatas = []

    for article in articles:
        full_text = f"{article['title']}\n\n{article['content']}"
        article_chunks = text_splitter.split_text(full_text)

        # Derive Unix timestamp once per article for efficient date-range filtering
        published_date_str = article.get("published_date", "")
        published_timestamp = 0
        if published_date_str:
            try:
                dt = datetime.fromisoformat(published_date_str.replace('Z', '+00:00'))
                published_timestamp = int(dt.timestamp())
            except Exception:
                pass

        for i, chunk in enumerate(article_chunks):
            chunks.append(chunk)
            metadatas.append({
                "title": article["title"],
                "source": article["source"],
                "published_date": published_date_str,
                "published_timestamp": published_timestamp,  # int; enables fast $gte/$lte filtering
                "url": article["url"],
                "chunk_index": i,
                "sentiment_label": article.get("sentiment_label", "neutral"),
                "sentiment_score": article.get("sentiment_score", 0.0),
                "sentiment_positive": article.get("sentiment_positive", 0.0),
                "sentiment_negative": article.get("sentiment_negative", 0.0),
                "sentiment_neutral": article.get("sentiment_neutral", 0.0),
                "sector": article.get("sector", "General Market")
            })

    return chunks, metadatas


def chunk_and_build_vectorstore(articles):
    """Chunk articles and build vectorstore."""
    print("\n" + "=" * 50)
    print("Building vectorstore")
    print("=" * 50)

    chunks, metadatas = build_chunks_and_metadata(articles)
    print(f"Created {len(chunks)} chunks from {len(articles)} articles")

    # Rebuild vectorstore
    if os.path.exists(VECTORSTORE_DIR):
        shutil.rmtree(VECTORSTORE_DIR)

    embedding_model = config.get('models', 'embedding_model')
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory=VECTORSTORE_DIR
    )

    print(f"Vectorstore saved to {VECTORSTORE_DIR}")
    return vectorstore


# Main

def main():
    if not FINNHUB_API_KEY:
        raise ValueError("FINNHUB_API_KEY not found in environment variables. Please check your .env file.")

    print("=" * 60)
    print("Curated news ingestion")
    print(f"Target: {TARGET_ARTICLE_COUNT} high-quality articles")
    print("=" * 60)

    # Fetch articles
    raw_articles = fetch_all_articles()

    # Smart filtering
    filtered_articles = apply_smart_filters(raw_articles)

    # Enrich with sentiment and sector
    enriched_articles = enrich_articles(filtered_articles)

    # Save
    os.makedirs(os.path.dirname(OUTPUT_ARTICLES_FILE), exist_ok=True)
    with open(OUTPUT_ARTICLES_FILE, "w", encoding="utf-8") as f:
        json.dump(enriched_articles, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(enriched_articles)} articles to {OUTPUT_ARTICLES_FILE}")

    # Build vectorstore
    vectorstore = chunk_and_build_vectorstore(enriched_articles)

    # Test
    print("\n" + "=" * 50)
    print("Testing")
    print("=" * 50)
    results = vectorstore.similarity_search("What is the Fed doing about inflation?", k=3)
    print("Test query results:")
    for i, r in enumerate(results):
        print(f"  {i+1}. [{r.metadata['sector']}] {r.metadata['title'][:60]}...")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()