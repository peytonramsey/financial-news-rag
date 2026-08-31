"""Tests that answers stay grounded in the retrieved articles.

These check the invariants the RAG pipeline depends on for trustworthy
answers: every chunk handed to the LLM is attributed to a real source, the
retrieved text appears verbatim in the prompt context (nothing paraphrased
away before the model sees it), and the sentiment/citation data shown to the
user matches what was actually retrieved.
"""

from langchain_core.documents import Document

import app


def test_build_context_with_attribution_includes_source_and_verbatim_content(sample_docs_with_scores):
    context = app._build_context_with_attribution(sample_docs_with_scores)

    for doc, _ in sample_docs_with_scores:
        assert doc.page_content in context, "retrieved text must appear verbatim in the LLM context"
        assert doc.metadata["source"] in context

    assert "[Article 1 | Reuters | 2026-08-20 | Sentiment: NEUTRAL]" in context
    assert "[Article 2 | Bloomberg | 2026-08-22 | Sentiment: POSITIVE]" in context
    assert "[Article 3 | CNBC | 2026-08-21 | Sentiment: NEGATIVE]" in context


def test_build_context_preserves_retrieval_order(sample_docs_with_scores):
    context = app._build_context_with_attribution(sample_docs_with_scores)
    positions = [context.index(doc.page_content) for doc, _ in sample_docs_with_scores]
    assert positions == sorted(positions)


def test_count_unique_sources_dedupes_by_url():
    docs = [
        (Document(page_content="a", metadata={"url": "https://x.com/1", "source": "Reuters"}), 0.1),
        (Document(page_content="b", metadata={"url": "https://x.com/1", "source": "Reuters"}), 0.2),
        (Document(page_content="c", metadata={"url": "https://x.com/2", "source": "CNBC"}), 0.3),
    ]
    count, names = app.count_unique_sources(docs)
    assert count == 2
    assert names == ["Reuters", "CNBC"]


def test_get_overall_sentiment_summary_computes_percentages(sample_docs_with_scores):
    summary = app.get_overall_sentiment_summary(sample_docs_with_scores)

    assert summary["total"] == 3
    assert summary["positive_count"] == 1
    assert summary["negative_count"] == 1
    assert summary["neutral_count"] == 1
    assert round(summary["positive_pct"]) == 33


def test_format_sources_with_sentiment_cites_every_retrieved_article(sample_docs_with_scores):
    html = app.format_sources_with_sentiment(sample_docs_with_scores)

    for doc, _ in sample_docs_with_scores:
        assert doc.metadata["url"] in html
        assert doc.metadata["title"] in html
        assert doc.metadata["sentiment_label"].upper() in html


def test_format_sources_with_sentiment_dedupes_same_url():
    docs = [
        (Document(page_content="a", metadata={
            "url": "https://x.com/1", "title": "T", "source": "Reuters",
            "sentiment_label": "positive", "sentiment_score": 0.9,
            "sector": "Financial", "published_date": "2026-08-20",
        }), 0.1),
        (Document(page_content="a-repeat", metadata={
            "url": "https://x.com/1", "title": "T", "source": "Reuters",
            "sentiment_label": "positive", "sentiment_score": 0.9,
            "sector": "Financial", "published_date": "2026-08-20",
        }), 0.2),
    ]
    html = app.format_sources_with_sentiment(docs)
    assert html.count("https://x.com/1") == 1


def test_format_sources_with_sentiment_no_docs_returns_placeholder():
    assert "No sources found" in app.format_sources_with_sentiment([])


def test_build_sentiment_context_reports_broadly_optimistic_tone():
    summary = {
        "total": 10, "positive_count": 8, "negative_count": 1, "neutral_count": 1,
        "positive_pct": 80, "negative_pct": 10, "neutral_pct": 10,
    }
    context = app._build_sentiment_context(summary, None)
    assert "broadly optimistic" in context
    assert "8/10 articles" in context


def test_build_sentiment_context_reports_broadly_pessimistic_tone():
    summary = {
        "total": 10, "positive_count": 1, "negative_count": 8, "neutral_count": 1,
        "positive_pct": 10, "negative_pct": 80, "neutral_pct": 10,
    }
    context = app._build_sentiment_context(summary, None)
    assert "broadly pessimistic" in context


def test_build_prompt_includes_question_context_and_sentiment():
    prompt = app._build_prompt("What about tech stocks?", "CONTEXT_BLOCK", "SENTIMENT_BLOCK")

    assert "What about tech stocks?" in prompt
    assert "CONTEXT_BLOCK" in prompt
    assert "SENTIMENT_BLOCK" in prompt
