"""Tests for the retrieval logic in app.py.

A fake vectorstore stands in for ChromaDB so these run without an embedding
model or a persisted index, while still exercising the real query/filter
construction app.py sends to Chroma.
"""

from datetime import datetime, timedelta

import app


class FakeVectorStore:
    """Records the call it received and returns canned results, like a stub
    of langchain_community.vectorstores.Chroma."""

    def __init__(self, docs_with_scores):
        self._docs_with_scores = docs_with_scores
        self.last_call = None

    def similarity_search_with_score(self, query, k, filter):
        self.last_call = {"query": query, "k": k, "filter": filter}
        return self._docs_with_scores[:k]


def test_date_filter_days_mapping():
    assert app.DATE_FILTER_DAYS == {"Last Week": 7, "Last 2 Weeks": 14, "Last Month": 30}


def test_retrieve_documents_passes_query_and_k_through(sample_docs_with_scores):
    fake = FakeVectorStore(sample_docs_with_scores)

    docs, elapsed_ms = app._retrieve_documents(fake, "tech earnings outlook", 2, date_filter="Last Month")

    assert fake.last_call["query"] == "tech earnings outlook"
    assert fake.last_call["k"] == 2
    assert docs == sample_docs_with_scores[:2]
    assert elapsed_ms >= 0


def test_retrieve_documents_applies_date_cutoff_for_last_week(sample_docs_with_scores):
    fake = FakeVectorStore(sample_docs_with_scores)

    before = int((datetime.now() - timedelta(days=7)).timestamp())
    app._retrieve_documents(fake, "q", 5, date_filter="Last Week")
    after = int((datetime.now() - timedelta(days=7)).timestamp())

    cutoff = fake.last_call["filter"]["published_timestamp"]["$gte"]
    assert before <= cutoff <= after


def test_retrieve_documents_last_2_weeks_uses_14_day_cutoff(sample_docs_with_scores):
    fake = FakeVectorStore(sample_docs_with_scores)

    expected = int((datetime.now() - timedelta(days=14)).timestamp())
    app._retrieve_documents(fake, "q", 5, date_filter="Last 2 Weeks")

    cutoff = fake.last_call["filter"]["published_timestamp"]["$gte"]
    assert abs(cutoff - expected) <= 2


def test_retrieve_documents_unrecognized_filter_defaults_to_30_days(sample_docs_with_scores):
    fake = FakeVectorStore(sample_docs_with_scores)

    expected = int((datetime.now() - timedelta(days=30)).timestamp())
    app._retrieve_documents(fake, "q", 5, date_filter="Bogus Range")

    cutoff = fake.last_call["filter"]["published_timestamp"]["$gte"]
    assert abs(cutoff - expected) <= 2


def test_get_date_range_formats_min_and_max(sample_docs_with_scores):
    result = app._get_date_range(sample_docs_with_scores)
    assert result == "08/20/2026 to 08/22/2026"


def test_get_date_range_single_document():
    from langchain_core.documents import Document
    doc = [(Document(page_content="x", metadata={"published_date": "2026-08-20T00:00:00"}), 0.1)]
    assert app._get_date_range(doc) == "08/20/2026"


def test_get_date_range_no_documents():
    assert app._get_date_range([]) == "N/A"
