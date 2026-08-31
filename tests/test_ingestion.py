"""Tests for the article filtering, dedup, and chunking logic in ingest_curated.py.

These exercise pure functions only: no network calls, no embedding model, no
Finnhub API key required.
"""

from datetime import datetime, timedelta

import ingest_curated as ic


def days_ago(n):
    return (datetime.now() - timedelta(days=n)).isoformat()


def test_is_blocked_source():
    assert ic.is_blocked_source("PR Newswire") is True
    assert ic.is_blocked_source("Reuters") is False


def test_is_high_quality_article_filters_blocklisted_source():
    article = {
        "title": "A" * 20,
        "content": "B" * 200,
        "source": "PR Newswire",
        "published_date": days_ago(1),
    }
    assert ic.is_high_quality_article(article) is False


def test_is_high_quality_article_filters_short_content():
    article = {
        "title": "A" * 20,
        "content": "short",
        "source": "Reuters",
        "published_date": days_ago(1),
    }
    assert ic.is_high_quality_article(article) is False


def test_is_high_quality_article_filters_short_title():
    article = {
        "title": "short",
        "content": "B" * 200,
        "source": "Reuters",
        "published_date": days_ago(1),
    }
    assert ic.is_high_quality_article(article) is False


def test_is_high_quality_article_filters_spam_keywords():
    article = {
        "title": "A sponsored article about the market",
        "content": "B" * 200,
        "source": "Reuters",
        "published_date": days_ago(1),
    }
    assert ic.is_high_quality_article(article) is False


def test_is_high_quality_article_filters_stale_articles():
    article = {
        "title": "A" * 20,
        "content": "B" * 200,
        "source": "Reuters",
        "published_date": days_ago(90),
    }
    assert ic.is_high_quality_article(article) is False


def test_is_high_quality_article_accepts_clean_recent_article():
    article = {
        "title": "Federal Reserve Holds Rates Steady Amid Inflation Data",
        "content": "The Federal Reserve announced today " * 10,
        "source": "Reuters",
        "published_date": days_ago(1),
    }
    assert ic.is_high_quality_article(article) is True


def test_is_relevant_article_matches_priority_ticker():
    article = {"title": "AAPL shares rise", "content": "Apple stock news for investors."}
    assert ic.is_relevant_article(article) is True


def test_is_relevant_article_matches_priority_topic():
    article = {"title": "Update", "content": "The Federal Reserve raised interest rates today."}
    assert ic.is_relevant_article(article) is True


def test_is_relevant_article_rejects_unrelated_content():
    article = {"title": "Local bakery wins award", "content": "A small bakery in town won a pie contest."}
    assert ic.is_relevant_article(article) is False


def test_calculate_quality_score_rewards_premium_sources():
    base = {"title": "T" * 20, "content": "C" * 200, "published_date": days_ago(1)}
    bloomberg = {**base, "source": "Bloomberg"}
    unknown = {**base, "source": "Some Random Blog"}
    assert ic.calculate_quality_score(bloomberg) > ic.calculate_quality_score(unknown)


def test_calculate_quality_score_penalizes_blocklisted_sources():
    base = {"title": "T" * 20, "content": "C" * 200, "published_date": days_ago(1)}
    blocked = {**base, "source": "PR Newswire"}
    unknown = {**base, "source": "Some Random Blog"}
    assert ic.calculate_quality_score(blocked) < ic.calculate_quality_score(unknown)


def test_deduplicate_by_title_collapses_near_duplicates(sample_articles):
    fed_articles = [a for a in sample_articles if "Fed" in a["title"]]
    assert len(fed_articles) == 2  # sanity check on the fixture

    unique = ic.deduplicate_by_title(fed_articles)
    assert len(unique) == 1


def test_deduplicate_by_title_keeps_distinct_articles(sample_articles):
    unique = ic.deduplicate_by_title(sample_articles)
    # 2 near-duplicate Fed articles collapse to 1; the other 2 are distinct.
    assert len(unique) == 3


def test_process_finnhub_articles_deduplicates_by_url_and_filters_short_summaries():
    raw = [
        {"headline": "Story A", "source": "Reuters", "url": "https://x.com/a",
         "summary": "A" * 100, "datetime": 1750000000},
        {"headline": "Story A dup", "source": "Reuters", "url": "https://x.com/a",
         "summary": "A" * 100, "datetime": 1750000000},
        {"headline": "Too short", "source": "Reuters", "url": "https://x.com/b",
         "summary": "short", "datetime": 1750000000},
        {"headline": "No url", "source": "Reuters", "url": "",
         "summary": "B" * 100, "datetime": 1750000000},
    ]
    processed = ic.process_finnhub_articles(raw)

    assert len(processed) == 1
    assert processed[0]["url"] == "https://x.com/a"
    assert processed[0]["data_source"] == "finnhub"
    assert processed[0]["published_date"]  # timestamp was converted


def test_build_chunks_and_metadata_carries_enrichment_fields():
    articles = [{
        "title": "Fed Signals Caution",
        "content": "Paragraph one. " * 200,
        "source": "Reuters",
        "url": "https://example.com/fed",
        "published_date": days_ago(1),
        "sentiment_label": "neutral",
        "sentiment_score": 0.55,
        "sector": "Financial",
    }]

    chunks, metadatas = ic.build_chunks_and_metadata(articles, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    assert len(chunks) == len(metadatas)
    assert all(m["source"] == "Reuters" for m in metadatas)
    assert all(m["sector"] == "Financial" for m in metadatas)
    assert all(m["sentiment_label"] == "neutral" for m in metadatas)
    assert metadatas[0]["published_timestamp"] > 0
    assert [m["chunk_index"] for m in metadatas] == list(range(len(metadatas)))


def test_build_chunks_and_metadata_handles_missing_published_date():
    articles = [{
        "title": "No Date Article",
        "content": "Some content here that is long enough to matter for chunking purposes.",
        "source": "Reuters",
        "url": "https://example.com/no-date",
        "published_date": "",
        "sector": "General Market",
    }]

    _, metadatas = ic.build_chunks_and_metadata(articles)

    assert metadatas[0]["published_timestamp"] == 0
    assert metadatas[0]["sentiment_label"] == "neutral"  # default when absent
