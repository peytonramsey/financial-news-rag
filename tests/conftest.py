"""Shared fixtures for the test suite."""

from datetime import datetime, timedelta

import pytest
from langchain_core.documents import Document


def make_doc(content, **metadata):
    return Document(page_content=content, metadata=metadata)


def days_ago(n):
    """ISO timestamp N days before now, for recency-dependent fixtures."""
    return (datetime.now() - timedelta(days=n)).isoformat()


@pytest.fixture
def sample_docs_with_scores():
    """(Document, distance_score) pairs shaped like Chroma's
    similarity_search_with_score output, as consumed by app.py."""
    return [
        (
            make_doc(
                "The Federal Reserve held interest rates steady, citing persistent inflation.",
                title="Fed Holds Rates Steady",
                source="Reuters",
                url="https://example.com/fed-holds",
                published_date="2026-08-20T12:00:00",
                sentiment_label="neutral",
                sentiment_score=0.62,
                sector="Financial",
            ),
            0.3,
        ),
        (
            make_doc(
                "Tech earnings beat expectations, led by strong cloud revenue growth.",
                title="Tech Earnings Beat",
                source="Bloomberg",
                url="https://example.com/tech-earnings",
                published_date="2026-08-22T09:30:00",
                sentiment_label="positive",
                sentiment_score=0.88,
                sector="Technology",
            ),
            0.5,
        ),
        (
            make_doc(
                "Oil prices dropped amid oversupply concerns and weak demand forecasts.",
                title="Oil Prices Slide",
                source="CNBC",
                url="https://example.com/oil-slide",
                published_date="2026-08-21T15:00:00",
                sentiment_label="negative",
                sentiment_score=0.71,
                sector="Energy",
            ),
            0.7,
        ),
    ]


@pytest.fixture
def sample_articles():
    """Raw articles in the shape the ingestion pipeline filters and chunks.
    Dates are relative to "now" so recency-based filtering stays valid
    however long after they were written the suite runs."""
    return [
        {
            "title": "Fed Holds Interest Rates Steady, Cites Inflation Data",
            "source": "Reuters",
            "published_date": days_ago(1),
            "url": "https://example.com/fed-caution",
            "content": (
                "The Federal Reserve indicated it would proceed cautiously with future "
                "interest rate cuts as inflation data remains mixed. "
            )
            * 5,
        },
        {
            "title": "Fed Holds Interest Rates Steady Amid Inflation Data",
            "source": "Reuters",
            "published_date": days_ago(1),
            "url": "https://example.com/fed-caution-2",
            "content": (
                "The Federal Reserve indicated it would proceed cautiously with future "
                "interest rate cuts as inflation data remains mixed. "
            )
            * 5,
        },
        {
            "title": "Company Announces New Product Line, Sponsored Content",
            "source": "PR Newswire",
            "published_date": days_ago(1),
            "url": "https://example.com/press-release",
            "content": "This sponsored press release announces a new product. " * 5,
        },
        {
            "title": "Too Short",
            "source": "Bloomberg",
            "published_date": days_ago(1),
            "url": "https://example.com/too-short",
            "content": "Short.",
        },
    ]
