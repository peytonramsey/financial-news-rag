# LangGraph Additions

Everything in this repo that exists specifically because of LangGraph — as opposed to the
surrounding Gradio/UI plumbing needed to expose it. For the full feature writeup see the
"How it works" section of [README.md](README.md); this file is scoped narrowly to the
orchestration layer itself.

## New file: `graph.py`

The RAG pipeline's pre-generation steps (contextualizing a follow-up, retrieving, grading
and retrying retrieval, summarizing sentiment, and assembling the final prompt) are modeled
as a LangGraph `StateGraph` instead of the flat function they used to be.

**State** (`RAGState`, extends `MessagesState`):
```python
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
```
`messages` (inherited from `MessagesState`) is the only field with a reducer (`add_messages`)
— it accumulates across turns via the checkpointer. Every other field is last-write-wins, so
`app.py` explicitly resets `date_filter` and `retry_count` on every `invoke()` to stop a prior
turn's widened date filter from leaking into the next question.

**Nodes:**

| Node | Does |
|---|---|
| `contextualize_query` | If the thread has prior turns, rewrites the follow-up into a standalone search query via one `llm_generate()` call (using `trim_messages(..., token_counter=len)` to cap how much history goes in). First-turn questions pass through untouched, no LLM call. |
| `retrieve` | Calls the existing `app._retrieve_documents(...)`. |
| `grade_retrieval` | Grades the best (lowest-distance) match's similarity against `rag.retrieval_grade_min_similarity_pct`. |
| `widen_search` | Bumps `date_filter` to the next wider tier (Last Week → Last 2 Weeks → Last Month) and increments `retry_count`. |
| `summarize_sentiment` | Calls the existing `app.get_overall_sentiment_summary` / `app._build_sentiment_context`. |
| `build_context` | Calls the existing `app._build_context_with_attribution`. |
| `build_prompt` | Calls the existing `app._build_prompt`, using `state["question"]` (literal user wording), not `state["search_query"]` (the retrieval-only rewrite). |

**Edges:**
```
START → contextualize_query → retrieve → grade_retrieval
grade_retrieval  →[conditional]→  widen_search | summarize_sentiment
widen_search → retrieve                      (loop-back)
summarize_sentiment → build_context → build_prompt → END
```
The conditional edge (`route_after_grade`) only routes to `widen_search` when the grade is
`"insufficient"` **and** `retry_count < adaptive_retrieval_max_retries` **and** a wider date
tier still exists — doubly bounded, so it cannot loop indefinitely at any config value, and a
question already scoped to "Last Month" never retries.

**Checkpointing:** `build_graph(vectorstore)` compiles with `MemorySaver()`, keyed by a
`thread_id` passed in `config={"configurable": {"thread_id": ...}}` on every `invoke()`. This
is what gives the app multi-turn memory — `contextualize_query` reads prior turns straight out
of the checkpointed `messages`.

**Why `import app` is deferred:** `app.py` imports `graph.py` at module load time, and every
node in `graph.py` calls back into `app.py`'s existing pure functions (`app.llm_generate`,
`app._retrieve_documents`, `app.score_to_similarity`, etc.) via attribute access. To avoid a
circular import, `build_graph()` does `import app` inside its own function body rather than at
module level — a no-op cache hit by the time it actually runs (called from `app.main()`, after
`app.py` has finished loading).

## New dependency

`requirements.txt`: `langgraph>=0.2.28`

## New config keys (`config.yaml`, under `rag:`)

```yaml
retrieval_grade_min_similarity_pct: 40  # below this, retrieval is graded "insufficient"
adaptive_retrieval_max_retries: 1
contextualize_history_max_messages: 6   # message count fed into the follow-up rewrite
```

## `app.py` changes made specifically to wire in the graph

- `import graph`, plus `from langchain_core.messages import HumanMessage, AIMessage` — the
  message types passed into/read out of the graph's checkpointed state.
- New global `rag_graph = None`, built once via `graph.build_graph(vectorstore)` in `main()`.
- `answer_question(question, date_filter, thread_id, history)` — gained the `thread_id`
  parameter, calls `rag_graph.invoke(...)` for everything through the final prompt, then
  `rag_graph.update_state(...)` after streaming to persist the assistant's turn into the
  thread for future follow-ups.
- `llm_generate` gained an optional `max_tokens` override so `contextualize_query`'s rewrite
  call can use a small cap (60) instead of the full analysis budget (800).
- `score_to_similarity(score)` — extracted from inline math so `grade_retrieval` and the
  existing source-card relevance display share one distance→similarity formula.
- `_build_contextualize_prompt(question, history_text)` — the prompt template
  `contextualize_query` uses for its rewrite call.

*(Not covered here since it's UI, not LangGraph: the `gr.Chatbot` swap, the "New
Conversation" button, and the per-session `thread_id_state` — those just expose the graph's
memory in the Gradio UI.)*

## New tests

`tests/test_graph.py` — 7 tests against `graph.build_graph()` directly (with a fake
vectorstore and a monkeypatched `app.llm_generate`): contextualization pass-through vs.
rewrite, sufficient/insufficient grading, the widen-retry tier progression, and that the
retry loop terminates cleanly rather than looping or erroring out.

## README.md

Stack table gained an "Orchestration" row (LangGraph: `StateGraph`, conditional edges,
`MemorySaver`); the "Retrieval + generation" steps now describe query contextualization and
the adaptive widen-retry as graph steps; the project-structure tree lists `graph.py`.
