"""Tests for the rule-based query clarity gate (query_clarity.py) and its
wiring into app.answer_question: vague questions must get a one-sentence
clarification without touching the graph or the LLM."""

import pytest
from langchain_core.messages import AIMessage

import app
from query_clarity import score_query_clarity

CLEAR_QUESTIONS = [
    "What are the main risks to tech stocks?",
    "What is the Federal Reserve doing about inflation?",
    "How is the healthcare sector performing?",
    "What's the sentiment on energy and oil stocks?",
    "Are consumers spending more or cutting back?",
    "Which sectors show the most positive sentiment?",
    "How did NVDA earnings go?",
    "What's happening with Apple?",
    "Compare JPMorgan and Goldman earnings",
    "Explain the impact of tariffs on retail",
]

VAGUE_QUESTIONS = [
    "",
    "hi",
    "stocks?",
    "tech stocks?",
    "Tesla?",
    "AAPL",
    "Apple earnings",
    "what's going on?",
    "tell me about the market",
    "anything new?",
    "give me stuff on stocks",
    "Why?",
    "asdfgh qwrtzx",
]


@pytest.mark.parametrize("question", CLEAR_QUESTIONS)
def test_clear_questions_pass(question):
    result = score_query_clarity(question, threshold=80)
    assert result.is_clear, (question, result.score, result.breakdown)
    assert result.clarification == ""


@pytest.mark.parametrize("question", VAGUE_QUESTIONS)
def test_vague_questions_fail_with_one_sentence_clarification(question):
    result = score_query_clarity(question, threshold=80)
    assert not result.is_clear, (question, result.score, result.breakdown)
    assert result.clarification
    # One sentence: no sentence break before the closing (optional quoted example).
    body = result.clarification.split(' e.g. "')[0]
    assert ". " not in body and "? " not in body


def test_score_is_bounded():
    for q in CLEAR_QUESTIONS + VAGUE_QUESTIONS:
        assert 0 <= score_query_clarity(q).score <= 100


def test_threshold_is_respected():
    q = "tell me about the market"
    score = score_query_clarity(q).score
    assert score_query_clarity(q, threshold=score).is_clear
    assert not score_query_clarity(q, threshold=score + 1).is_clear


def test_threshold_defaults_to_config():
    assert score_query_clarity("stocks?").threshold == app.config.get("query_clarity", "min_score")


@pytest.mark.parametrize(
    "question",
    ["What about energy?", "And Microsoft?", "What about their earnings?", "Why did that happen?"],
)
def test_short_follow_ups_pass_only_with_history(question):
    assert not score_query_clarity(question, has_history=False, threshold=80).is_clear
    assert score_query_clarity(question, has_history=True, threshold=80).is_clear


def test_bare_follow_up_still_needs_clarifying_with_history():
    assert not score_query_clarity("Why?", has_history=True, threshold=80).is_clear


def test_clarification_targets_missing_intent():
    result = score_query_clarity("Apple earnings", threshold=80)
    assert "Apple" in result.clarification
    assert result.clarification.startswith("What would you like to know")


def test_clarification_targets_missing_topic():
    result = score_query_clarity("what's going on?", threshold=80)
    assert "company, sector, or market topic" in result.clarification


def test_all_caps_sentence_is_not_read_as_tickers():
    # "NOW" and "IT" are tickers/ticker-like, but not in a shouted sentence.
    assert score_query_clarity("IS IT GOOD NOW", threshold=80).breakdown["topic"] == 0


class ExplodingGraph:
    """Fails the test if the RAG pipeline is touched."""

    def invoke(self, *args, **kwargs):
        raise AssertionError("graph must not run for a vague question")

    def get_state(self, config):
        class Snapshot:
            values = {"messages": []}
        return Snapshot()


def test_answer_question_short_circuits_vague_question(monkeypatch):
    monkeypatch.setattr(app, "rag_graph", ExplodingGraph())

    def no_llm(*args, **kwargs):
        raise AssertionError("LLM must not be called for a vague question")

    monkeypatch.setattr(app, "llm_generate", no_llm)

    outputs = list(app.answer_question("stocks?", "Last Month", "thread-vague", []))

    assert len(outputs) == 1
    history, latency, sources, _, sources_html, context = outputs[0]
    assert history[0] == {"role": "user", "content": "stocks?"}
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == score_query_clarity("stocks?").clarification
    assert "clarity" in sources.lower()
    assert latency == sources_html == context == ""


def test_answer_question_uses_graph_history_for_follow_ups(monkeypatch):
    class AnsweredThreadGraph(ExplodingGraph):
        def get_state(self, config):
            class Snapshot:
                values = {"messages": [AIMessage(content="Prior answer.")]}
            return Snapshot()

    graph_stub = AnsweredThreadGraph()
    monkeypatch.setattr(app, "rag_graph", graph_stub)

    assert app._has_answered_turns({"configurable": {"thread_id": "t"}}) is True
    # With an answered turn on the thread, a short follow-up clears the gate and
    # reaches the graph (which this stub turns into an assertion -> error message).
    outputs = list(app.answer_question("What about energy?", "Last Month", "t", []))
    assert "graph must not run" in outputs[-1][0][-1]["content"]


def test_has_answered_turns_false_without_graph(monkeypatch):
    monkeypatch.setattr(app, "rag_graph", None)
    assert app._has_answered_turns({"configurable": {"thread_id": "t"}}) is False
