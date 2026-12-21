"""LangGraph orchestration for the pre-generation RAG pipeline.

Owns everything from the incoming question through the final assembled
prompt string: follow-up query contextualization, retrieval, an adaptive
retry that widens the date filter when the best match is weak, sentiment
summarization, and context/prompt assembly. Token-by-token LLM generation
stays in app.py (the app's LLM backends aren't LangChain chat models, and
custom/token-level graph streaming is out of scope here).

`build_graph()` imports app.py lazily (inside the function body, not at
module level) to avoid a circular import: app.py imports this module at
load time to call build_graph() from main(), so by the time build_graph()
actually runs, app.py has already finished loading and `import app` here is
just a sys.modules cache hit. Every node calls `app.xxx(...)` via attribute
access (never `from app import xxx`) so tests can monkeypatch app.py
functions and have graph.py's nodes see the patched version.
"""

from typing import Literal

from langchain_core.messages import trim_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from config_loader import get_config

config = get_config()


class RAGState(MessagesState):
    question: str
    date_filter: str
    search_query: str
    docs_with_scores: list
    retrieval_time_ms: float
    retry_count: int
    retrieval_grade: str
    sentiment_summary: dict
    sentiment_context: str
    context: str
    prompt: str


def build_graph(vectorstore):
    """Construct and compile the RAG orchestration graph for a loaded vectorstore."""
    import app

    num_sources = config.get('rag', 'default_num_sources')
    min_similarity = config.get('rag', 'retrieval_grade_min_similarity_pct')
    max_retries = config.get('rag', 'adaptive_retrieval_max_retries')
    history_max_messages = config.get('rag', 'contextualize_history_max_messages')

    def contextualize_query(state: RAGState) -> dict:
        """Rewrite a follow-up question into a standalone search query using
        recent conversation history. First-turn questions (no prior history
        beyond the current one) pass through unchanged, at no LLM cost."""
        messages = state["messages"]
        if len(messages) <= 1:
            return {"search_query": state["question"]}

        trimmed = trim_messages(
            messages[:-1], max_tokens=history_max_messages, strategy="last", token_counter=len
        )
        history_text = "\n".join(f"{m.type}: {m.content}" for m in trimmed)
        rewrite_prompt = app._build_contextualize_prompt(state["question"], history_text)
        standalone_query = app.llm_generate(rewrite_prompt, stream=False, max_tokens=60).strip()
        return {"search_query": standalone_query or state["question"]}

    def retrieve(state: RAGState) -> dict:
        docs_with_scores, retrieval_time_ms = app._retrieve_documents(
            vectorstore, state["search_query"], num_sources, state["date_filter"]
        )
        return {"docs_with_scores": docs_with_scores, "retrieval_time_ms": retrieval_time_ms}

    def grade_retrieval(state: RAGState) -> dict:
        """Grade retrieval quality from the best (lowest-distance) match so
        route_after_grade can decide whether to widen and retry."""
        docs_with_scores = state["docs_with_scores"]
        if not docs_with_scores:
            return {"retrieval_grade": "insufficient"}
        best_similarity = app.score_to_similarity(min(score for _, score in docs_with_scores))
        grade = "insufficient" if best_similarity < min_similarity else "sufficient"
        return {"retrieval_grade": grade}

    def route_after_grade(state: RAGState) -> Literal["widen_search", "summarize_sentiment"]:
        tiers = list(app.DATE_FILTER_DAYS.keys())
        current_idx = tiers.index(state["date_filter"]) if state["date_filter"] in tiers else len(tiers) - 1
        has_wider_tier = current_idx < len(tiers) - 1
        if (
            state["retrieval_grade"] == "insufficient"
            and state.get("retry_count", 0) < max_retries
            and has_wider_tier
        ):
            return "widen_search"
        return "summarize_sentiment"

    def widen_search(state: RAGState) -> dict:
        tiers = list(app.DATE_FILTER_DAYS.keys())
        current_idx = tiers.index(state["date_filter"])
        return {
            "date_filter": tiers[current_idx + 1],
            "retry_count": state.get("retry_count", 0) + 1,
        }

    def summarize_sentiment(state: RAGState) -> dict:
        sentiment_summary = app.get_overall_sentiment_summary(state["docs_with_scores"])
        sentiment_context = app._build_sentiment_context(sentiment_summary, None)
        return {"sentiment_summary": sentiment_summary, "sentiment_context": sentiment_context}

    def build_context(state: RAGState) -> dict:
        return {"context": app._build_context_with_attribution(state["docs_with_scores"])}

    def build_prompt(state: RAGState) -> dict:
        # Uses state["question"] (the user's literal wording), not search_query
        # (the retrieval-only rewrite) — the analyst answer should address what
        # the user actually asked, not a machine-paraphrased version of it.
        prompt = app._build_prompt(state["question"], state["context"], state["sentiment_context"])
        return {"prompt": prompt}

    builder = StateGraph(RAGState)
    for name, fn in [
        ("contextualize_query", contextualize_query),
        ("retrieve", retrieve),
        ("grade_retrieval", grade_retrieval),
        ("widen_search", widen_search),
        ("summarize_sentiment", summarize_sentiment),
        ("build_context", build_context),
        ("build_prompt", build_prompt),
    ]:
        builder.add_node(name, fn)

    builder.add_edge(START, "contextualize_query")
    builder.add_edge("contextualize_query", "retrieve")
    builder.add_edge("retrieve", "grade_retrieval")
    builder.add_conditional_edges("grade_retrieval", route_after_grade)
    builder.add_edge("widen_search", "retrieve")
    builder.add_edge("summarize_sentiment", "build_context")
    builder.add_edge("build_context", "build_prompt")
    builder.add_edge("build_prompt", END)

    return builder.compile(checkpointer=MemorySaver())
