"""Tests for the LangGraph RAG orchestration in graph.py.

A fake vectorstore stands in for ChromaDB (same style as test_retrieval.py's
FakeVectorStore, extended with a call log so the retry loop's re-invocation
of retrieval is directly observable). app.llm_generate is monkeypatched so
the contextualize_query tests don't need real model access.
"""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

import app
import graph


class FakeVectorStore:
    """Records every call it received and returns canned results."""

    def __init__(self, docs_with_scores):
        self._docs_with_scores = docs_with_scores
        self.calls = []

    def similarity_search_with_score(self, query, k, filter):
        self.calls.append({"query": query, "k": k, "filter": filter})
        return self._docs_with_scores[:k]


def make_doc(content, **metadata):
    return Document(page_content=content, metadata=metadata)


def weak_match_docs():
    """A single doc whose distance score grades as "insufficient" against
    the default retrieval_grade_min_similarity_pct (40): score 1.6 with the
    default similarity_distance_divisor (2) -> (1 - 1.6/2)*100 = 20%."""
    return [(make_doc("Thin coverage of the topic.", title="T", source="X", url="u"), 1.6)]


def invoke_graph(rag_graph, thread_id, question, date_filter="Last Month"):
    return rag_graph.invoke(
        {
            "question": question,
            "date_filter": date_filter,
            "messages": [HumanMessage(content=question)],
            "retry_count": 0,
        },
        {"configurable": {"thread_id": thread_id}},
    )


class LLMSpy:
    """Records every call and returns a fixed canned response."""

    def __init__(self, response="unused"):
        self.response = response
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.response


def test_contextualize_query_passes_through_with_no_history(monkeypatch, sample_docs_with_scores):
    spy = LLMSpy()
    monkeypatch.setattr(app, "llm_generate", spy)

    fake = FakeVectorStore(sample_docs_with_scores)
    rag_graph = graph.build_graph(fake)

    invoke_graph(rag_graph, "thread-no-history", "What are the risks to tech stocks?")

    assert spy.calls == []
    assert fake.calls[0]["query"] == "What are the risks to tech stocks?"


def test_contextualize_query_rewrites_with_prior_history(monkeypatch, sample_docs_with_scores):
    monkeypatch.setattr(app, "llm_generate", LLMSpy("unused"))

    fake = FakeVectorStore(sample_docs_with_scores)
    rag_graph = graph.build_graph(fake)
    thread_id = "thread-with-history"
    config = {"configurable": {"thread_id": thread_id}}

    invoke_graph(rag_graph, thread_id, "What are the risks to tech stocks?")
    rag_graph.update_state(config, {"messages": [AIMessage(content="Some prior answer.")]})

    spy = LLMSpy("  What are Apple's recent earnings?  ")
    monkeypatch.setattr(app, "llm_generate", spy)

    invoke_graph(rag_graph, thread_id, "What about their earnings?")

    assert len(spy.calls) == 1
    assert fake.calls[-1]["query"] == "What are Apple's recent earnings?"


def test_grade_retrieval_sufficient_for_good_match(sample_docs_with_scores):
    fake = FakeVectorStore(sample_docs_with_scores)
    rag_graph = graph.build_graph(fake)

    final_state = invoke_graph(rag_graph, "thread-good-match", "tech earnings outlook")

    assert final_state["retrieval_grade"] == "sufficient"


def test_grade_retrieval_insufficient_for_weak_match():
    fake = FakeVectorStore(weak_match_docs())
    rag_graph = graph.build_graph(fake)

    # "Last Month" is the widest tier, so no retry fires even though the grade is weak
    final_state = invoke_graph(rag_graph, "thread-weak-match", "obscure topic", date_filter="Last Month")

    assert final_state["retrieval_grade"] == "insufficient"


def test_grade_retrieval_insufficient_for_no_docs():
    fake = FakeVectorStore([])
    rag_graph = graph.build_graph(fake)

    final_state = invoke_graph(rag_graph, "thread-no-docs", "no matches at all", date_filter="Last Month")

    assert final_state["retrieval_grade"] == "insufficient"


def test_widen_search_progresses_date_filter_tier_on_weak_match():
    fake = FakeVectorStore(weak_match_docs())
    rag_graph = graph.build_graph(fake)

    final_state = invoke_graph(rag_graph, "thread-widen", "obscure topic", date_filter="Last Week")

    assert final_state["date_filter"] == "Last 2 Weeks"
    assert final_state["retry_count"] == 1
    assert len(fake.calls) == 2
    assert fake.calls[0]["filter"] != fake.calls[1]["filter"]


def test_retry_loop_terminates_and_still_produces_a_prompt():
    fake = FakeVectorStore(weak_match_docs())
    rag_graph = graph.build_graph(fake)

    final_state = invoke_graph(rag_graph, "thread-terminates", "obscure topic", date_filter="Last Week")

    # default adaptive_retrieval_max_retries=1 -> exactly one retry, then proceeds
    # rather than looping again or erroring out
    assert len(fake.calls) == 2
    assert final_state["retrieval_grade"] == "insufficient"
    assert final_state["prompt"]
