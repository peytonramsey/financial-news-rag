# Gradio interface for Financial News RAG System

# pyrefly: ignore [missing-import]
import functools
import html

# pyrefly: ignore [missing-import]
import json

# pyrefly: ignore [missing-import]
import os
import time

# pyrefly: ignore [missing-import]
import uuid

# pyrefly: ignore [missing-import]
from collections import Counter, defaultdict

# pyrefly: ignore [missing-import]
from datetime import datetime, timedelta

import gradio as gr

# pyrefly: ignore [missing-import]
from gradio.themes.utils import colors, fonts, sizes

# pyrefly: ignore [missing-import]
from langchain_community.embeddings import HuggingFaceEmbeddings

# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import Chroma

# pyrefly: ignore [missing-import]
from langchain_core.messages import AIMessage, HumanMessage

import graph

# pyrefly: ignore [missing-import]
from config_loader import get_config
from query_clarity import score_query_clarity

# Load configuration
config = get_config()

# LLM Backend Configuration
# Set USE_HF_INFERENCE=true for HuggingFace Spaces deployment
USE_HF_INFERENCE = os.getenv("USE_HF_INFERENCE", "true").lower() == "true"
HF_MODEL = config.get('models', 'huggingface_model')

if USE_HF_INFERENCE:
    # pyrefly: ignore [missing-import]
    from huggingface_hub import InferenceClient
    # New HuggingFace API (Feb 2025) - uses provider routing
    hf_client = InferenceClient(
        api_key=os.getenv("HF_TOKEN")
    )
    LLM_BACKEND = "HuggingFace Serverless Inference"
else:
    # pyrefly: ignore [missing-import]
    import ollama
    LLM_BACKEND = "Ollama (local)"

# Custom "Fintech Fresh" theme
fintech_theme = gr.themes.Soft(
    primary_hue=colors.indigo,
    secondary_hue=colors.teal,
    neutral_hue=colors.slate,
    font=fonts.GoogleFont("Poppins"),
    font_mono=fonts.GoogleFont("JetBrains Mono"),
    radius_size=sizes.radius_lg,
    text_size=sizes.text_md,
).set(
    button_primary_background_fill="linear-gradient(135deg, *primary_500, *secondary_500)",
    button_primary_background_fill_hover="linear-gradient(135deg, *primary_600, *secondary_600)",
    button_primary_text_color="white",
    block_title_text_weight="600",
    block_label_text_weight="500",
)


# Configuration
VECTORSTORE_DIR = config.get('paths', 'vectorstore_dir')
OLLAMA_MODEL = config.get('models', 'ollama_model')

# Populated by main() at startup; left as None so importing this module
# (e.g. for tests) doesn't require loading the vector store.
vectorstore = None
rag_graph = None


def format_date(date_str):
    """Convert ISO date to MM/DD/YYYY format."""
    try:
        # Handle both YYYY-MM-DD and full ISO timestamps
        if 'T' in date_str:
            date_obj = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        else:
            date_obj = datetime.strptime(date_str[:10], '%Y-%m-%d')
        return date_obj.strftime('%m/%d/%Y')
    except Exception:
        return date_str


def _hf_stream_generator(messages, max_tokens):
    """Generate streaming response from HuggingFace."""
    for chunk in hf_client.chat_completion(
        model=HF_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        stream=True
    ):
        if chunk.choices and chunk.choices[0].delta.content:
            yield {"content": chunk.choices[0].delta.content}


def _ollama_stream_generator(messages, model):
    """Generate streaming response from Ollama."""
    for chunk in ollama.chat(model=model, messages=messages, stream=True):
        yield {"content": chunk["message"]["content"]}


def llm_generate(prompt, stream=False, max_tokens=None):
    """Unified LLM interface for Ollama or HuggingFace.

    max_tokens defaults to config's models.max_tokens; pass an override for
    calls that don't need the full analysis budget (e.g. query rewriting).
    """
    messages = [{"role": "user", "content": prompt}]

    if USE_HF_INFERENCE:
        max_tokens = max_tokens if max_tokens is not None else config.get('models', 'max_tokens')
        if stream:
            return _hf_stream_generator(messages, max_tokens)
        response = hf_client.chat_completion(
            model=HF_MODEL,
            messages=messages,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    else:
        if stream:
            return _ollama_stream_generator(messages, OLLAMA_MODEL)
        response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
        return response["message"]["content"]


def load_vectorstore():
    """Load the ChromaDB vector store."""
    embeddings = HuggingFaceEmbeddings(
        model_name=config.get('models', 'embedding_model'),
        model_kwargs={"device": config.get('models', 'embedding_device')}
    )
    vectorstore = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings
    )
    return vectorstore


def get_index_stats():
    """Get statistics about the index."""
    try:
        articles_file = config.get('paths', 'articles_file')
        with open(articles_file, encoding="utf-8") as f:
            articles = json.load(f)

        num_articles = len(articles)
        sources = set(a.get("source", "Unknown") for a in articles)

        # Get date range directly from vectorstore metadata (reflects what is actually indexed)
        date_range = "Unknown"
        try:
            result = vectorstore._collection.get(include=["metadatas"])
            timestamps = [
                m.get("published_timestamp")
                for m in result["metadatas"]
                if m.get("published_timestamp")
            ]
            if timestamps:
                min_date = datetime.fromtimestamp(min(timestamps)).strftime('%m/%d/%Y')
                max_date = datetime.fromtimestamp(max(timestamps)).strftime('%m/%d/%Y')
                date_range = f"{min_date} to {max_date}"
        except Exception:
            # Fallback to JSON file dates
            dates = sorted([a.get("published_date", "")[:10] for a in articles if a.get("published_date")])
            if dates:
                date_range = f"{format_date(dates[0])} to {format_date(dates[-1])}"

        # Get actual chunk count from vectorstore
        try:
            est_chunks = vectorstore._collection.count()
        except Exception:
            est_chunks = num_articles * 2  # Rough estimate

        return {
            "articles": num_articles,
            "sources": len(sources),
            "chunks": est_chunks,
            "date_range": date_range
        }
    except Exception:
        return {
            "articles": "N/A",
            "sources": "N/A",
            "chunks": "N/A",
            "date_range": "N/A"
        }


def get_overall_sentiment_stats():
    """Calculate overall sentiment distribution across all articles by sector."""
    try:
        articles_file = config.get('paths', 'articles_file')
        with open(articles_file, encoding="utf-8") as f:
            articles = json.load(f)

        # Group by sector
        sector_stats = defaultdict(lambda: {'positive': 0, 'negative': 0, 'neutral': 0, 'total': 0})

        for article in articles:
            sector = article.get('sector', 'General Market')
            sentiment = article.get('sentiment_label', 'neutral')

            sector_stats[sector][sentiment] += 1
            sector_stats[sector]['total'] += 1

        # Calculate percentages and format output
        result = {}
        for sector, stats in sector_stats.items():
            total = stats['total']
            result[sector] = {
                'positive': stats['positive'],
                'negative': stats['negative'],
                'neutral': stats['neutral'],
                'total': total,
                'positive_pct': (stats['positive'] / total * 100) if total > 0 else 0,
                'negative_pct': (stats['negative'] / total * 100) if total > 0 else 0,
                'neutral_pct': (stats['neutral'] / total * 100) if total > 0 else 0,
            }

        return result
    except Exception as e:
        print(f"Error calculating overall sentiment: {e}")
        return {}


def count_unique_sources(docs):
    """Count unique sources and return source names."""
    seen_urls = set()
    source_names = []
    for doc, _score in docs:
        url = doc.metadata.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_names.append(doc.metadata.get("source", "Unknown"))
    return len(seen_urls), source_names


# Sentiment analysis functions removed - sentiment shown on individual article cards


def score_to_similarity(score):
    """Convert a Chroma distance score (lower = more similar) to a 0-100 similarity percentage."""
    divisor = config.get('rag', 'similarity_distance_divisor')
    return max(0, (1 - score / divisor)) * 100


SENTIMENT_COLORS = {
    'positive': '#22c55e',
    'neutral': '#94a3b8',
    'negative': '#ef4444',
}


def _sentiment_bar(positive, neutral, negative, height=8):
    """Stacked positive/neutral/negative bar as inline HTML."""
    total = positive + neutral + negative
    if total == 0:
        return ""
    segments = "".join(
        f"<div style='width: {count / total * 100:.1f}%; background: {SENTIMENT_COLORS[label]};'></div>"
        for label, count in (("positive", positive), ("neutral", neutral), ("negative", negative))
        if count
    )
    return f"<div class='sent-bar' style='height: {height}px;'>{segments}</div>"


def _sentiment_legend():
    return "<div class='sentiment-legend'>" + "".join(
        f"<span><i style='background: {color};'></i>{label.capitalize()}</span>"
        for label, color in SENTIMENT_COLORS.items()
    ) + "</div>"


def format_sources_with_sentiment(docs_with_scores):
    """Format source documents as sentiment-tagged cards for HTML display."""
    sources = []
    seen = set()

    for doc, score in docs_with_scores:
        meta = doc.metadata
        url = meta.get("url", "")

        if url in seen:
            continue
        seen.add(url)

        similarity = score_to_similarity(score)
        sentiment_label = meta.get('sentiment_label', 'neutral')
        sentiment_score = meta.get('sentiment_score', 0.0)
        sector = meta.get('sector', 'General Market')
        color = SENTIMENT_COLORS.get(sentiment_label, SENTIMENT_COLORS['neutral'])
        title = html.escape(meta.get('title', 'No Title'))
        source = html.escape(meta.get('source', 'Unknown'))
        date = format_date(meta.get('published_date', 'Unknown')[:10])

        sources.append(f"""
        <div class='source-card' style='border-left-color: {color};'>
            <div class='source-title'>{title}</div>
            <div class='source-badges'>
                <span class='badge' style='background: {color};'>{sentiment_label.upper()} {sentiment_score:.0%}</span>
                <span class='badge badge-sector'>{html.escape(sector)}</span>
                <span class='badge'>Relevance {similarity:.0f}%</span>
            </div>
            <div class='source-meta'>
                {source} · {date} · <a href='{html.escape(url, quote=True)}' target='_blank' rel='noopener'>Read article →</a>
            </div>
        </div>
        """)

    return "".join(sources) if sources else "<p class='panel-sub'>No sources found.</p>"


def render_sources_panel(question, docs_with_scores, sentiment_summary):
    """Right-hand panel for an answered question: what was asked, the
    sentiment mix of the retrieved articles, then one card per source."""
    shown_question = question if len(question) <= 90 else question[:87].rstrip() + "…"
    pos = sentiment_summary.get('positive_count', 0)
    neu = sentiment_summary.get('neutral_count', 0)
    neg = sentiment_summary.get('negative_count', 0)
    return f"""
    <div class='panel-heading'>Sources for “{html.escape(shown_question)}”</div>
    <div class='panel-sub'>{pos + neu + neg} retrieved chunks · {pos} positive · {neu} neutral · {neg} negative</div>
    {_sentiment_bar(pos, neu, neg)}
    {format_sources_with_sentiment(docs_with_scores)}
    """


def render_sector_snapshot(overall_sentiment):
    """Empty-state panel: sentiment across the whole index, by sector."""
    if not overall_sentiment:
        return render_panel_notice("Sources appear here after each answer", "")
    rows = []
    for sector, s in sorted(overall_sentiment.items(), key=lambda kv: kv[1]['total'], reverse=True):
        rows.append(f"""
        <div class='sector-row'>
            <div class='sector-row-head'><span>{html.escape(sector)}</span><span>{s['total']} articles</span></div>
            {_sentiment_bar(s['positive'], s['neutral'], s['negative'], height=6)}
        </div>
        """)
    return f"""
    <div class='panel-heading'>Sources appear here after each answer</div>
    <div class='panel-sub'>Meanwhile, here's the sentiment across every indexed article, by sector:</div>
    {''.join(rows)}
    {_sentiment_legend()}
    """


def render_panel_notice(heading, detail):
    return f"<div class='panel-heading'>{html.escape(heading)}</div><div class='panel-sub'>{html.escape(detail)}</div>"


def get_overall_sentiment_summary(docs_with_scores):
    """Calculate overall sentiment statistics."""
    sentiments = [doc.metadata.get('sentiment_label', 'neutral') for doc, score in docs_with_scores]
    sentiment_counts = Counter(sentiments)
    total = len(sentiments)

    return {
        'positive_count': sentiment_counts.get('positive', 0),
        'negative_count': sentiment_counts.get('negative', 0),
        'neutral_count': sentiment_counts.get('neutral', 0),
        'positive_pct': (sentiment_counts.get('positive', 0) / total * 100) if total > 0 else 0,
        'negative_pct': (sentiment_counts.get('negative', 0) / total * 100) if total > 0 else 0,
        'neutral_pct': (sentiment_counts.get('neutral', 0) / total * 100) if total > 0 else 0,
        'total': total
    }


DATE_FILTER_DAYS = {
    "Last Week": 7,
    "Last 2 Weeks": 14,
    "Last Month": 30,
}


def _retrieve_documents(vectorstore, search_query, num_sources, date_filter="Last Month"):
    """Retrieve documents and measure time, with date-range filtering applied for every option."""
    start = time.time()

    days_back = DATE_FILTER_DAYS.get(date_filter, 30)
    cutoff_ts = int((datetime.now() - timedelta(days=days_back)).timestamp())
    chroma_filter = {"published_timestamp": {"$gte": cutoff_ts}}

    docs_with_scores = vectorstore.similarity_search_with_score(
        search_query, k=num_sources, filter=chroma_filter
    )
    retrieval_time = (time.time() - start) * 1000
    return docs_with_scores, retrieval_time


def _get_date_range(docs_with_scores):
    """Extract and format date range from documents."""
    doc_dates = [doc.metadata.get("published_date", "")[:10] for doc, score in docs_with_scores]
    doc_dates = sorted([d for d in doc_dates if d])
    if len(doc_dates) >= 2:
        return f"{format_date(doc_dates[0])} to {format_date(doc_dates[-1])}"
    return format_date(doc_dates[0]) if doc_dates else "N/A"


def _build_sentiment_context(sentiment_summary, sector_sentiments):
    """Build an interpretive sentiment context string for the prompt."""
    total = sentiment_summary['total']
    pos_pct = sentiment_summary['positive_pct']
    neg_pct = sentiment_summary['negative_pct']

    if pos_pct >= 60:
        tone = "broadly optimistic"
    elif neg_pct >= 60:
        tone = "broadly pessimistic"
    elif neg_pct >= 40:
        tone = "cautious with notable downside concerns"
    elif pos_pct >= 40:
        tone = "cautiously optimistic"
    else:
        tone = "mixed with no clear directional bias"

    lines = [
        "SENTIMENT DATA (FinBERT analysis of retrieved articles):",
        f"- Overall tone: {tone}",
        f"- Positive: {sentiment_summary['positive_count']}/{total} articles ({pos_pct:.0f}%)",
        f"- Negative: {sentiment_summary['negative_count']}/{total} articles ({neg_pct:.0f}%)",
        f"- Neutral:  {sentiment_summary['neutral_count']}/{total} articles ({neg_pct:.0f}%)",
    ]
    return "\n".join(lines)


def _build_context_with_attribution(docs_with_scores):
    """Build context string with per-article source labels for citation."""
    sections = []
    for i, (doc, _) in enumerate(docs_with_scores, 1):
        meta = doc.metadata
        date_str = meta.get('published_date', '')[:10]
        source = meta.get('source', 'Unknown')
        sentiment = meta.get('sentiment_label', 'neutral').upper()
        header = f"[Article {i} | {source} | {date_str} | Sentiment: {sentiment}]"
        sections.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def _build_prompt(question, context, sentiment_context):
    """Build the LLM prompt."""
    return f"""You are a senior financial news analyst with deep expertise in market dynamics, corporate performance, and macroeconomic trends.

{sentiment_context}

NEWS ARTICLES:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Lead with a direct, substantive answer to the question; do not hedge unnecessarily
- Synthesize findings across the articles; do not summarize each one in isolation
- Reference specific sources, companies, data points, or events by name to back your claims
- Interpret the sentiment data: explain what the tone distribution signals about market confidence or risk for this topic
- Identify the key risks, opportunities, or diverging signals present in the coverage
- If articles present conflicting views, analyze the tension and explain which signal appears stronger and why
- If context is insufficient to fully answer, state clearly what is known and what is uncertain
- Close with a concise forward-looking takeaway grounded in the evidence

ANALYSIS:"""


def _build_contextualize_prompt(question, history_text):
    """Build a prompt asking the LLM to rewrite a follow-up question into a
    standalone search query, given recent conversation history."""
    return f"""Given the conversation history and a follow-up question, rewrite the \
follow-up question as a standalone question that captures all context needed for \
document search. Do not answer the question, only rewrite it. If the follow-up is \
already standalone, return it unchanged.

CONVERSATION HISTORY:
{history_text}

FOLLOW-UP QUESTION: {question}

STANDALONE QUESTION:"""


def answer_question(question, date_filter, thread_id, history):
    """Process a question through the LangGraph RAG pipeline and stream the
    answer into the chat history.

    Yields (chat history, stats line, sources panel HTML, raw context). The
    sources panel is filled as soon as retrieval finishes, before the LLM
    starts writing, so the evidence shows up first and the answer streams
    in beside it.

    The graph (graph.rag_graph) owns retrieval, adaptive date-widening
    retries, sentiment summarization, and prompt assembly; the checkpointer
    (keyed by thread_id) gives it access to prior turns for follow-up query
    contextualization. Token streaming stays here since the app's LLM
    backends aren't LangChain chat models.
    """
    if not question.strip():
        yield history, gr.skip(), gr.skip(), gr.skip()
        return

    graph_config = {"configurable": {"thread_id": thread_id}}

    # Clarity gate: pure-Python heuristics, so a vague question costs no
    # retrieval, no contextualize rewrite, and no LLM tokens.
    if config.get('query_clarity', 'enabled', default=True):
        clarity = score_query_clarity(question, has_history=_has_answered_turns(graph_config))
        if not clarity.is_clear:
            history = history + [
                {"role": "user", "content": question},
                {"role": "assistant", "content": clarity.clarification},
            ]
            notice = render_panel_notice(
                "No sources for this question",
                f"It scored {clarity.score}% on clarity (needs {clarity.threshold}%), "
                "so nothing was retrieved and no AI was used.",
            )
            yield history, "", notice, ""
            return

    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": ""},
    ]

    try:
        start_time = time.time()

        graph_state = rag_graph.invoke(
            {
                "question": question,
                "date_filter": date_filter,
                "messages": [HumanMessage(content=question)],
                "retry_count": 0,
            },
            graph_config,
        )
        docs_with_scores = graph_state["docs_with_scores"]
        prompt = graph_state["prompt"]

        # Evidence first: show the sources before the answer starts streaming
        history[-1]["content"] = "Analyzing..."
        sources_panel = render_sources_panel(question, docs_with_scores, graph_state["sentiment_summary"])
        yield history, "", sources_panel, graph_state["context"]

        answer = ""
        for chunk in llm_generate(prompt, stream=True):
            answer += chunk["content"]
            history[-1]["content"] = answer
            # Skip the panels while streaming so the sources don't re-render on every token
            yield history, gr.skip(), gr.skip(), gr.skip()

        # Persist the assistant turn so future follow-ups can contextualize against it
        rag_graph.update_state(graph_config, {"messages": [AIMessage(content=answer)]})

        total_time = (time.time() - start_time) * 1000
        num_sources, source_names = count_unique_sources(docs_with_scores)
        unique_outlets = len(set(source_names))
        doc_date_range = _get_date_range(docs_with_scores)
        stats_line = (
            f"{total_time / 1000:.1f}s · {num_sources} articles from {unique_outlets} outlets"
            f" · {doc_date_range}"
        )
        yield history, stats_line, gr.skip(), gr.skip()

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        if not USE_HF_INFERENCE:
            error_msg += "\n\nMake sure Ollama is running with: `ollama serve`"
        history[-1]["content"] = error_msg
        yield history, "", gr.skip(), gr.skip()


def _has_answered_turns(graph_config):
    """Whether this conversation thread already holds an answered turn, so
    short follow-ups ("what about energy?") can be scored with that context.
    Read from the LangGraph checkpoint rather than the Gradio chat history so
    clarification-only turns (which never reach the graph) don't count."""
    try:
        snapshot = rag_graph.get_state(graph_config)
        return any(isinstance(m, AIMessage) for m in snapshot.values.get("messages", []))
    except Exception:
        return False


def new_conversation(empty_panel_html=""):
    """Start a fresh conversation thread and reset every panel. The old
    thread_id's MemorySaver state becomes unreferenced (never cleaned up)
    but that's fine at this app's scale and process lifetime (a
    single-process Gradio demo).

    Returns (chat history, thread id, input box, stats line, sources panel,
    raw context)."""
    return [], str(uuid.uuid4()), "", "", empty_panel_html, ""


def _take_question(question):
    """Move the typed question out of the input box so it clears on send."""
    return "", question


def _take_example(evt: gr.SelectData):
    """Ask a clicked example question straight away."""
    return evt.value["text"]


EXAMPLE_QUESTIONS = [
    "What are the main risks to tech stocks?",
    "What is the Federal Reserve doing about inflation?",
    "What's the sentiment on energy and oil stocks?",
    "Which sectors show the most positive sentiment?",
]


# Custom CSS. Colours use Gradio's theme variables so everything reads in
# both light and dark mode.
custom_css = """
.gradio-container {
    max-width: 1200px !important;
}
#app-header h1 {
    margin-bottom: 4px;
}
#app-header p,
#answer-stats p,
#clarity-note p {
    color: var(--body-text-color-subdued);
    font-size: var(--text-sm);
    margin: 0;
}
#context-output textarea {
    overflow-y: auto !important;
    max-height: 300px;
}
.panel-heading {
    font-weight: 600;
    color: var(--body-text-color);
    margin-bottom: 4px;
    overflow-wrap: anywhere;
}
.panel-sub {
    font-size: var(--text-sm);
    color: var(--body-text-color-subdued);
    margin-bottom: 10px;
}
.sent-bar {
    display: flex;
    width: 100%;
    border-radius: 999px;
    overflow: hidden;
    background: var(--border-color-primary);
    margin: 4px 0 14px;
}
.source-card {
    border-left: 4px solid;
    padding: 10px 12px;
    margin: 0 0 10px;
    background: var(--background-fill-secondary);
    border-radius: 6px;
}
.source-title {
    font-weight: 600;
    line-height: 1.35;
    color: var(--body-text-color);
    margin-bottom: 6px;
    overflow-wrap: anywhere;
}
.source-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
}
.badge {
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    color: white;
    background: #64748b;
}
.badge-sector {
    background: #6366f1;
}
.source-meta {
    font-size: 13px;
    color: var(--body-text-color-subdued);
}
.source-meta a {
    color: var(--color-accent);
    text-decoration: none;
}
.sector-row {
    margin-bottom: 12px;
}
.sector-row .sent-bar {
    margin: 4px 0 0;
}
.sector-row-head {
    display: flex;
    justify-content: space-between;
    font-size: var(--text-sm);
    color: var(--body-text-color);
}
.sector-row-head span:last-child {
    color: var(--body-text-color-subdued);
}
.sentiment-legend {
    display: flex;
    gap: 14px;
    font-size: 12px;
    color: var(--body-text-color-subdued);
}
.sentiment-legend i {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 5px;
}
"""

def build_demo(stats, overall_sentiment):
    """Construct the Gradio Blocks UI.

    Kept separate from module import time so `app.py` can be imported (e.g. by
    tests) without loading the vector store or building the interface.
    """
    total_articles = sum(s['total'] for s in overall_sentiment.values())
    total_positive = sum(s['positive'] for s in overall_sentiment.values())
    total_negative = sum(s['negative'] for s in overall_sentiment.values())
    total_neutral = sum(s['neutral'] for s in overall_sentiment.values())
    pos_pct = (total_positive / total_articles * 100) if total_articles > 0 else 0
    neg_pct = (total_negative / total_articles * 100) if total_articles > 0 else 0
    neu_pct = (total_neutral / total_articles * 100) if total_articles > 0 else 0

    llm_name = HF_MODEL.split("/")[-1] if USE_HF_INFERENCE else OLLAMA_MODEL
    snapshot_html = render_sector_snapshot(overall_sentiment)

    with gr.Blocks(title="Financial News RAG Analyst") as demo:

        # Per-session LangGraph checkpoint thread; a fresh UUID per browser session
        thread_id_state = gr.State(value=lambda: str(uuid.uuid4()))
        # The question being answered, so the input box can clear as soon as it's sent
        pending_question = gr.State("")

        # Header: title + one line of index stats
        gr.Markdown(
            f"# Financial News RAG Analyst\n"
            f"{stats['articles']} articles · {stats['sources']} sources · "
            f"{len(overall_sentiment)} sectors · {stats['date_range']} · "
            f"Sentiment {pos_pct:.0f}% positive / {neu_pct:.0f}% neutral / {neg_pct:.0f}% negative",
            elem_id="app-header",
        )

        with gr.Row(equal_height=False):
            # Left: the conversation
            with gr.Column(scale=3):
                chatbot_display = gr.Chatbot(
                    show_label=False,
                    height=520,
                    placeholder="**Ask about recent financial news**<br>Pick an example or type your own question below.",
                    examples=[{"text": q} for q in EXAMPLE_QUESTIONS],
                    elem_id="analysis-output",
                )
                stats_display = gr.Markdown("", elem_id="answer-stats")

                with gr.Row(equal_height=True):
                    question_input = gr.Textbox(
                        show_label=False,
                        placeholder="Ask about a company, sector, or market topic…",
                        lines=1,
                        max_lines=4,
                        scale=5,
                        container=False,
                        autofocus=True,
                    )
                    submit_btn = gr.Button("Analyze", variant="primary", scale=1, min_width=110)

                gr.Markdown(
                    "Be specific: name a company, sector, or topic and what you want to know. "
                    "Vague questions get a one-line clarification request instead of an answer.",
                    elem_id="clarity-note",
                )

                with gr.Row(equal_height=True):
                    date_filter_radio = gr.Radio(
                        choices=list(DATE_FILTER_DAYS.keys()),
                        value="Last Month",
                        show_label=False,
                        container=False,
                        scale=4,
                    )
                    new_conversation_btn = gr.Button("New chat", size="sm", variant="secondary", scale=1, min_width=100)

            # Right: the evidence behind the latest answer
            with gr.Column(scale=2):
                gr.Markdown("#### Sources")
                sources_output = gr.HTML(snapshot_html, max_height=440, elem_id="sources-panel")
                with gr.Accordion("Raw context the AI saw", open=False):
                    context_display = gr.Textbox(
                        show_label=False,
                        lines=10,
                        interactive=False,
                        elem_id="context-output",
                    )

        with gr.Accordion("Under the hood", open=False):
            gr.Markdown(f"""
            **Models:** {llm_name} via {LLM_BACKEND} · FinBERT sentiment · MiniLM embeddings

            ### RAG Pipeline
            1. **Ingestion:** Finnhub API → curated articles with smart filtering and quality scoring
            2. **Sentiment Analysis:** FinBERT classification (positive/negative/neutral) per article
            3. **Sector Classification:** Ticker + keyword-based categorization
            4. **Chunking:** RecursiveCharacterTextSplitter (1000 chars, 100 overlap)
            5. **Embedding:** sentence-transformers/all-MiniLM-L6-v2 (384 dims)
            6. **Storage:** ChromaDB with cosine similarity search + sentiment metadata
            7. **Clarity gate:** Rule-based scoring (no LLM) of topic, intent, and specificity; questions under the threshold get a one-line clarification request instead of an answer
            8. **Retrieval:** LangGraph-orchestrated adaptive semantic search — widens the date range and retries when the best match is weak
            9. **Synthesis:** {LLM_BACKEND} with sentiment-aware context and multi-turn conversation memory (LangGraph `MemorySaver`, per-session thread)
            10. **Post-processing:** Source attribution + relevance scoring + individual sentiment labels

            ### Infrastructure
            - **LLM Backend:** {LLM_BACKEND}
            - **Vector DB:** ChromaDB (persistent storage)
            - **UI Framework:** Gradio

            ### Deployment Modes
            - **Local:** Set `USE_HF_INFERENCE=false` → uses Ollama
            - **HuggingFace Spaces:** Set `USE_HF_INFERENCE=true` → uses HF Inference API
            """)

        answer_inputs = [pending_question, date_filter_radio, thread_id_state, chatbot_display]
        answer_outputs = [chatbot_display, stats_display, sources_output, context_display]

        gr.on(
            triggers=[submit_btn.click, question_input.submit],
            fn=_take_question,
            inputs=question_input,
            outputs=[question_input, pending_question],
        ).then(fn=answer_question, inputs=answer_inputs, outputs=answer_outputs)

        chatbot_display.example_select(
            fn=_take_example, outputs=pending_question
        ).then(fn=answer_question, inputs=answer_inputs, outputs=answer_outputs)

        new_conversation_btn.click(
            fn=functools.partial(new_conversation, snapshot_html),
            outputs=[chatbot_display, thread_id_state, question_input, stats_display, sources_output, context_display],
        )

    return demo


def main():
    global vectorstore, rag_graph

    print("Loading vector store...")
    vectorstore = load_vectorstore()
    rag_graph = graph.build_graph(vectorstore)
    stats = get_index_stats()
    overall_sentiment = get_overall_sentiment_stats()
    print("Ready!")
    print(f"LLM Backend: {LLM_BACKEND}")

    demo = build_demo(stats, overall_sentiment)
    demo.launch(debug=True, theme=fintech_theme, css=custom_css)


if __name__ == "__main__":
    main()
