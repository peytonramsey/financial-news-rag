# Gradio interface for Financial News RAG System

import gradio as gr
from gradio.themes.utils import colors, fonts, sizes
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import time
import json
import os
import plotly.graph_objects as go
import numpy as np
from collections import Counter, defaultdict
from datetime import datetime
from config_loader import get_config

# Load configuration
config = get_config()

# LLM Backend Configuration
# Set USE_HF_INFERENCE=true for HuggingFace Spaces deployment
USE_HF_INFERENCE = os.getenv("USE_HF_INFERENCE", "true").lower() == "true"
HF_MODEL = config.get('models', 'huggingface_model')

# MLflow is optional (disabled in HF Spaces deployment)
ENABLE_MLFLOW = os.getenv("ENABLE_MLFLOW", "true").lower() == "true" and not USE_HF_INFERENCE
if ENABLE_MLFLOW:
    import mlflow

if USE_HF_INFERENCE:
    from huggingface_hub import InferenceClient
    hf_client = InferenceClient(HF_MODEL, token=os.getenv("HF_TOKEN"))
    LLM_BACKEND = "HuggingFace Inference API"
else:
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
MLFLOW_EXPERIMENT = config.get('mlflow', 'experiment_name')

# Set up MLflow (if enabled)
if ENABLE_MLFLOW:
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def format_date(date_str):
    """Convert ISO date to MM/DD/YYYY format."""
    try:
        # Handle both YYYY-MM-DD and full ISO timestamps
        if 'T' in date_str:
            date_obj = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
        else:
            date_obj = datetime.strptime(date_str[:10], '%Y-%m-%d')
        return date_obj.strftime('%m/%d/%Y')
    except:
        return date_str


def _hf_stream_generator(messages, max_tokens):
    """Generate streaming response from HuggingFace."""
    for chunk in hf_client.chat_completion(messages=messages, max_tokens=max_tokens, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            yield {"content": chunk.choices[0].delta.content}


def _ollama_stream_generator(messages, model):
    """Generate streaming response from Ollama."""
    for chunk in ollama.chat(model=model, messages=messages, stream=True):
        yield {"content": chunk["message"]["content"]}


def llm_generate(prompt, stream=False):
    """Unified LLM interface for Ollama or HuggingFace."""
    messages = [{"role": "user", "content": prompt}]

    if USE_HF_INFERENCE:
        max_tokens = config.get('models', 'max_tokens')
        if stream:
            return _hf_stream_generator(messages, max_tokens)
        response = hf_client.chat_completion(messages=messages, max_tokens=max_tokens)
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
        with open(articles_file, "r", encoding="utf-8") as f:
            articles = json.load(f)

        num_articles = len(articles)
        sources = set(a.get("source", "Unknown") for a in articles)

        # Get date range
        dates = [a.get("published_date", "")[:10] for a in articles if a.get("published_date")]
        dates = sorted([d for d in dates if d])
        date_range = f"{format_date(dates[0])} to {format_date(dates[-1])}" if dates else "Unknown"

        # Estimate chunks (rough: articles * avg chunks per article)
        est_chunks = num_articles * 2  # Rough estimate

        return {
            "articles": num_articles,
            "sources": len(sources),
            "chunks": est_chunks,
            "date_range": date_range
        }
    except:
        return {
            "articles": "N/A",
            "sources": "N/A",
            "chunks": "N/A",
            "date_range": "N/A"
        }


def count_unique_sources(docs):
    """Count unique sources and return source names."""
    seen_urls = set()
    source_names = []
    for doc, score in docs:
        url = doc.metadata.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_names.append(doc.metadata.get("source", "Unknown"))
    return len(seen_urls), source_names


# Sentiment analysis functions

def aggregate_sentiment_by_sector(docs_with_scores):
    """Aggregate sentiment scores by sector."""
    sector_sentiments = defaultdict(lambda: {'positive': [], 'negative': [], 'neutral': [], 'count': 0})

    for doc, score in docs_with_scores:
        sector = doc.metadata.get('sector', 'General Market')
        sector_sentiments[sector]['positive'].append(doc.metadata.get('sentiment_positive', 0.0))
        sector_sentiments[sector]['negative'].append(doc.metadata.get('sentiment_negative', 0.0))
        sector_sentiments[sector]['neutral'].append(doc.metadata.get('sentiment_neutral', 0.0))
        sector_sentiments[sector]['count'] += 1

    # Calculate averages
    for sector in sector_sentiments:
        sector_sentiments[sector]['positive'] = np.mean(sector_sentiments[sector]['positive'])
        sector_sentiments[sector]['negative'] = np.mean(sector_sentiments[sector]['negative'])
        sector_sentiments[sector]['neutral'] = np.mean(sector_sentiments[sector]['neutral'])

    return sector_sentiments


def create_sector_sentiment_chart(sector_sentiments):
    """Create 100% stacked bar chart for sector sentiment."""
    if not sector_sentiments:
        # Return empty figure if no data
        fig = go.Figure()
        fig.update_layout(
            title='No sentiment data available',
            height=400
        )
        return fig

    sectors = list(sector_sentiments.keys())
    positive_scores = [sector_sentiments[s]['positive'] for s in sectors]
    negative_scores = [sector_sentiments[s]['negative'] for s in sectors]
    neutral_scores = [sector_sentiments[s]['neutral'] for s in sectors]
    counts = [sector_sentiments[s]['count'] for s in sectors]

    fig = go.Figure()

    # Positive bars (bottom of stack)
    fig.add_trace(go.Bar(
        name='Positive',
        x=sectors,
        y=positive_scores,
        marker_color='#22c55e',
        text=[f"{p:.1%}" if p > 0.05 else '' for p in positive_scores],
        textposition='inside',
        textfont=dict(color='white', size=11),
        hovertemplate='<b>%{x}</b><br>Positive: %{y:.1%}<extra></extra>'
    ))

    # Neutral bars (middle of stack)
    fig.add_trace(go.Bar(
        name='Neutral',
        x=sectors,
        y=neutral_scores,
        marker_color='#9ca3af',
        text=[f"{n:.1%}" if n > 0.05 else '' for n in neutral_scores],
        textposition='inside',
        textfont=dict(color='white', size=11),
        hovertemplate='<b>%{x}</b><br>Neutral: %{y:.1%}<extra></extra>'
    ))

    # Negative bars (top of stack)
    fig.add_trace(go.Bar(
        name='Negative',
        x=sectors,
        y=negative_scores,
        marker_color='#ef4444',
        text=[f"{n:.1%}" if n > 0.05 else '' for n in negative_scores],
        textposition='inside',
        textfont=dict(color='white', size=11),
        hovertemplate='<b>%{x}</b><br>Negative: %{y:.1%}<extra></extra>'
    ))

    fig.update_layout(
        title={
            'text': 'Sentiment Analysis by Sector',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'weight': 'bold'}
        },
        xaxis_title='Sector',
        yaxis_title='Sentiment Distribution',
        barmode='stack',
        height=450,
        showlegend=True,
        hovermode='x unified',
        plot_bgcolor='white',
        yaxis=dict(
            range=[0, 1],
            tickformat='.0%',
            gridcolor='#e5e7eb'
        ),
        xaxis=dict(
            tickangle=-45 if len(sectors) > 3 else 0,
            tickfont=dict(size=11)
        ),
        margin=dict(b=140 if len(sectors) > 3 else 100, t=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    # Add article count annotations below each sector - positioned lower to avoid overlap
    for i, (sector, count) in enumerate(zip(sectors, counts)):
        fig.add_annotation(
            x=sector,
            y=-0.25,
            text=f"({count} article{'s' if count != 1 else ''})",
            showarrow=False,
            font=dict(size=9, color='#6b7280'),
            xref='x',
            yref='paper'
        )

    return fig


def format_sources_with_sentiment(docs_with_scores):
    """Format source documents with sentiment for HTML display."""
    sources = []
    seen = set()

    for doc, score in docs_with_scores:
        meta = doc.metadata
        url = meta.get("url", "")

        if url in seen:
            continue
        seen.add(url)

        # Convert distance to similarity percentage
        divisor = config.get('rag', 'similarity_distance_divisor')
        similarity = max(0, (1 - score / divisor)) * 100

        # Get sentiment data
        sentiment_label = meta.get('sentiment_label', 'neutral')
        sentiment_score = meta.get('sentiment_score', 0.0)
        sector = meta.get('sector', 'General Market')

        # Sentiment colors
        color_map = {
            'positive': '#22c55e',
            'negative': '#ef4444',
            'neutral': '#94a3b8'
        }

        color = color_map.get(sentiment_label, '#94a3b8')

        # Build HTML for this source
        html = f"""
        <div style='border-left: 4px solid {color}; padding: 12px; margin: 12px 0; background: #f9fafb; border-radius: 4px;'>
            <div style='margin-bottom: 8px;'>
                <strong style='font-size: 15px; line-height: 1.4; display: block; word-wrap: break-word; color: #000000;'>{meta.get('title', 'No Title')}</strong>
            </div>
            <div style='display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;'>
                <span style='padding: 3px 8px; background: {color}; color: white; border-radius: 4px; font-size: 12px; font-weight: 500;'>
                    {sentiment_label.upper()} ({sentiment_score:.0%})
                </span>
                <span style='padding: 3px 8px; background: #6366f1; color: white; border-radius: 4px; font-size: 12px;'>
                    {sector}
                </span>
                <span style='padding: 3px 8px; background: #64748b; color: white; border-radius: 4px; font-size: 12px;'>
                    Relevance: {similarity:.0f}%
                </span>
            </div>
            <div style='font-size: 13px; color: #64748b; margin-bottom: 4px;'>
                {meta.get('source', 'Unknown')} • {format_date(meta.get('published_date', 'Unknown')[:10])}
            </div>
            <a href='{url}' target='_blank' style='font-size: 13px; color: #6366f1; text-decoration: none;'>
                Read Full Article →
            </a>
        </div>
        """
        sources.append(html)

    return "".join(sources) if sources else "<p>No sources found.</p>"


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


def expand_query(original_query):
    """Expand query with related financial terms using LLM."""
    expansion_prompt = f"""Given this financial news query, suggest 3-5 related search terms
that would help retrieve more comprehensive results. Return ONLY the terms, comma-separated.

Query: {original_query}

Related terms:"""

    try:
        expanded_terms = llm_generate(expansion_prompt, stream=False).strip()

        # Combine original + expanded for search
        full_query = f"{original_query} {expanded_terms}"

        return {
            'original': original_query,
            'expanded_terms': expanded_terms,
            'full_query': full_query
        }
    except Exception:
        # Fall back to original query if expansion fails
        return {
            'original': original_query,
            'expanded_terms': '',
            'full_query': original_query
        }


def _prepare_search_query(question, enable_expansion):
    """Prepare search query with optional expansion."""
    if enable_expansion:
        expansion = expand_query(question)
        return expansion['full_query'], expansion['expanded_terms']
    return question, "(disabled)"


def _retrieve_documents(search_query, num_sources):
    """Retrieve documents and measure time."""
    start = time.time()
    docs_with_scores = vectorstore.similarity_search_with_score(search_query, k=num_sources)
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
    """Build sentiment context string for prompt."""
    lines = ["\n\nSENTIMENT OVERVIEW:"]
    lines.append(f"- {sentiment_summary['positive_count']} positive articles ({sentiment_summary['positive_pct']:.0f}%)")
    lines.append(f"- {sentiment_summary['negative_count']} negative articles ({sentiment_summary['negative_pct']:.0f}%)")
    lines.append(f"- {sentiment_summary['neutral_count']} neutral articles ({sentiment_summary['neutral_pct']:.0f}%)")

    if sector_sentiments:
        lines.append("\nBy Sector:")
        for sector, data in sector_sentiments.items():
            lines.append(f"- {sector}: {data['positive']:.0%} positive, {data['negative']:.0%} negative ({data['count']} articles)")

    return "\n".join(lines)


def _build_prompt(question, context, sentiment_context):
    """Build the LLM prompt."""
    return f"""You are a helpful financial news analyst. Use the following news article excerpts to answer the question.
Consider the sentiment distribution when providing your analysis.
If you cannot answer based on the provided context, say so clearly.
{sentiment_context}
Context from news articles:
{context}

Question: {question}

Provide a clear answer based on the news articles, acknowledging sentiment trends where relevant."""


def _log_to_mlflow(question, expanded_terms, enable_expansion, num_sources_slider, retrieval_time, llm_time, total_time, num_sources):
    """Log metrics to MLflow if enabled."""
    if not ENABLE_MLFLOW:
        return

    model_name = HF_MODEL if USE_HF_INFERENCE else OLLAMA_MODEL
    with mlflow.start_run():
        mlflow.log_param("question", question[:500])
        mlflow.log_param("expanded_terms", expanded_terms[:500] if expanded_terms else "")
        mlflow.log_param("model", model_name)
        mlflow.log_param("llm_backend", LLM_BACKEND)
        mlflow.log_param("query_expansion_enabled", enable_expansion)
        mlflow.log_param("num_results_requested", num_sources_slider)
        mlflow.log_metric("retrieval_time_ms", retrieval_time)
        mlflow.log_metric("llm_time_ms", llm_time)
        mlflow.log_metric("total_time_ms", total_time)
        mlflow.log_metric("num_sources", num_sources)


def answer_question(question, num_sources_slider, enable_expansion):
    """Process a question and return answer with detailed metrics and sentiment analysis."""
    if not question.strip():
        yield "", "", "", "", "", "", "", None
        return

    try:
        start_time = time.time()

        # Query expansion
        if enable_expansion:
            yield "Expanding query...", "", "", "", "", "", "", None
        search_query, expanded_terms = _prepare_search_query(question, enable_expansion)

        # Retrieval
        docs_with_scores, retrieval_time = _retrieve_documents(search_query, num_sources_slider)

        # Sentiment analysis
        sector_sentiments = aggregate_sentiment_by_sector(docs_with_scores)
        sentiment_chart = create_sector_sentiment_chart(sector_sentiments)
        sentiment_summary = get_overall_sentiment_summary(docs_with_scores)

        # Build context
        context = "\n\n---\n\n".join([doc.page_content for doc, score in docs_with_scores])
        num_sources, source_names = count_unique_sources(docs_with_scores)
        doc_date_range = _get_date_range(docs_with_scores)

        # Build prompt
        sentiment_context = _build_sentiment_context(sentiment_summary, sector_sentiments)
        prompt = _build_prompt(question, context, sentiment_context)

        # LLM generation
        yield "Analyzing...", "", "", "", "", "", expanded_terms, sentiment_chart
        llm_start = time.time()
        answer = ""
        for chunk in llm_generate(prompt, stream=True):
            answer += chunk["content"]
            yield answer, "", "", "", "", "", expanded_terms, sentiment_chart

        # Metrics
        llm_time = (time.time() - llm_start) * 1000
        total_time = (time.time() - start_time) * 1000
        unique_outlets = len(set(source_names))

        # Logging
        _log_to_mlflow(question, expanded_terms, enable_expansion, num_sources_slider,
                       retrieval_time, llm_time, total_time, num_sources)

        # Format and yield final outputs
        latency_str = f"{total_time/1000:.1f}s"
        sources_str = f"{num_sources} articles from {unique_outlets} outlets"
        sources_detail = format_sources_with_sentiment(docs_with_scores)
        yield answer, latency_str, sources_str, doc_date_range, sources_detail, context, expanded_terms, sentiment_chart

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        if not USE_HF_INFERENCE:
            error_msg += "\n\nMake sure Ollama is running with: `ollama serve`"
        yield error_msg, "", "", "", "", "", "", None


def clear_outputs():
    """Clear all outputs."""
    return "", "", "", "", "", "", "", "", None


# Initialize vectorstore
print("Loading vector store...")
vectorstore = load_vectorstore()
stats = get_index_stats()
print("Ready!")
print(f"LLM Backend: {LLM_BACKEND}")
if ENABLE_MLFLOW:
    print(f"MLflow experiment: {MLFLOW_EXPERIMENT}")
    print("View logs with: mlflow ui")
else:
    print("MLflow: disabled (deployment mode)")


# Custom CSS
custom_css = """
.gradio-container {
    max-width: 1200px !important;
}
/* Hide scrollbars on small metric textboxes only */
#metric-latency textarea,
#metric-sources textarea,
#metric-daterange textarea {
    overflow: hidden !important;
}
/* Ensure main analysis box is scrollable */
#analysis-output textarea {
    overflow-y: auto !important;
    max-height: 400px;
}
#context-output textarea {
    overflow-y: auto !important;
    max-height: 300px;
}
"""

# Create Gradio Blocks interface
with gr.Blocks(title="Financial News RAG Analyst") as demo:

    # Hero Section
    llm_name = "Zephyr-7B" if USE_HF_INFERENCE else "Phi-3 Mini"
    gr.Markdown(f"""
    # Financial News RAG Analyst with Sentiment Analysis

    Answers questions about recent market news by retrieving and synthesizing information from 100 curated articles across CNBC, Bloomberg, MarketWatch, and Seeking Alpha. Includes sentiment analysis by sector to help you understand market sentiment trends.

    **Powered by:** Retrieval Augmented Generation (RAG) + {llm_name} + FinBERT + ChromaDB
    """)

    # System Status Dashboard
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown(f"""
            ### Index Status
            - **Articles:** {stats['articles']}
            - **Sources:** {stats['sources']}
            - **Chunks:** ~{stats['chunks']}
            - **Date Range:** {stats['date_range']}
            - **Last Update:** Recently
            """)

        with gr.Column(scale=1):
            gr.Markdown(f"""
            ### Performance
            - **Avg Latency:** ~3-5s
            - **Avg Sources/Query:** 4-5
            - **Embedding Model:** all-MiniLM-L6-v2
            - **LLM:** {llm_name}
            """)

    gr.Markdown("---")

    # Main Query Interface
    with gr.Row():
        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="Ask about recent financial news",
                placeholder="e.g., What are the main risks to tech stocks this week?",
                lines=2
            )

            with gr.Row():
                submit_btn = gr.Button("Analyze", variant="primary", scale=2)
                clear_btn = gr.Button("Clear", scale=1)

            # Advanced options
            with gr.Accordion("Advanced Options", open=False):
                num_sources_slider = gr.Slider(
                    3, 10, value=5, step=1,
                    label="Number of sources to retrieve",
                    info="More sources = more comprehensive but slower"
                )
                enable_expansion_checkbox = gr.Checkbox(
                    value=True,
                    label="Enable Query Expansion",
                    info="Use LLM to add related terms (slower but more comprehensive)"
                )

            # Example questions
            gr.Markdown("### Example Questions")
            gr.Examples(
                examples=[
                    ["What are the main risks to tech stocks?"],
                    ["What is the Federal Reserve doing about inflation?"],
                    ["How is the healthcare sector performing?"],
                    ["What's the sentiment on energy and oil stocks?"],
                    ["Are consumers spending more or cutting back?"],
                    ["Which sectors show the most positive sentiment?"],
                ],
                inputs=question_input,
            )

        # Results Section
        with gr.Column(scale=3):
            answer_output = gr.Textbox(
                label="Analysis",
                lines=10,
                interactive=False,
                elem_id="analysis-output"
            )

            # Sentiment Analysis Chart
            sentiment_chart_output = gr.Plot(
                label="Sentiment Analysis by Sector",
                show_label=True
            )

            # Query metrics
            with gr.Row():
                latency_display = gr.Textbox(label="Response Time", interactive=False, scale=1, max_lines=2, elem_id="metric-latency")
                sources_count = gr.Textbox(label="Sources Used", interactive=False, scale=1, max_lines=2, elem_id="metric-sources")
                date_range_display = gr.Textbox(label="Date Range", interactive=False, scale=1, max_lines=3, elem_id="metric-daterange")

            # Source breakdown
            with gr.Accordion("Source Details & Citations", open=True):
                sources_output = gr.HTML()

            # Retrieved context
            with gr.Accordion("Retrieved Context (What the AI Saw)", open=False):
                context_display = gr.Textbox(
                    label="Raw chunks used for answer generation",
                    lines=10,
                    interactive=False,
                    elem_id="context-output"
                )

            # Query Expansion
            with gr.Accordion("Query Expansion (Advanced)", open=False):
                expansion_output = gr.Textbox(
                    label="Expanded Search Terms",
                    info="System automatically adds related terms to improve retrieval",
                    interactive=False,
                    lines=2
                )

    gr.Markdown("---")

    # Technical Details Footer
    with gr.Accordion("Technical Architecture", open=False):
        gr.Markdown(f"""
        ### RAG Pipeline
        1. **Ingestion:** Finnhub API + NewsAPI → 100 curated articles from 4+ sources (CNBC, Bloomberg, MarketWatch, Seeking Alpha)
        2. **Sentiment Analysis:** FinBERT classification (positive/negative/neutral)
        3. **Sector Classification:** Ticker + keyword-based categorization
        4. **Chunking:** RecursiveCharacterTextSplitter (1000 chars, 100 overlap)
        5. **Embedding:** sentence-transformers/all-MiniLM-L6-v2 (384 dims)
        6. **Storage:** ChromaDB with cosine similarity search + sentiment metadata
        7. **Query Expansion:** LLM-generated related terms (optional, toggle in Advanced Options)
        8. **Retrieval:** Top-K semantic search (configurable K)
        9. **Sentiment Aggregation:** Sector-level sentiment analysis of retrieved docs
        10. **Synthesis:** {LLM_BACKEND} with sentiment-aware context
        11. **Post-processing:** Source attribution + relevance scoring + sentiment visualization

        ### Infrastructure
        - **LLM Backend:** {LLM_BACKEND}
        - **Vector DB:** ChromaDB (persistent storage)
        - **Experiment Tracking:** MLflow
        - **UI Framework:** Gradio

        ### Deployment Modes
        - **Local:** Set `USE_HF_INFERENCE=false` → uses Ollama
        - **HuggingFace Spaces:** Set `USE_HF_INFERENCE=true` → uses HF Inference API

        ### Metrics Logged (MLflow)
        - Retrieval time, LLM time, total latency
        - Number of sources retrieved
        - Query expansion enabled/disabled

        View MLflow dashboard: `mlflow ui` → http://localhost:5000
        """)

    # Connect functions
    submit_btn.click(
        fn=answer_question,
        inputs=[question_input, num_sources_slider, enable_expansion_checkbox],
        outputs=[answer_output, latency_display, sources_count, date_range_display, sources_output, context_display, expansion_output, sentiment_chart_output]
    )

    question_input.submit(
        fn=answer_question,
        inputs=[question_input, num_sources_slider, enable_expansion_checkbox],
        outputs=[answer_output, latency_display, sources_count, date_range_display, sources_output, context_display, expansion_output, sentiment_chart_output]
    )

    clear_btn.click(
        fn=clear_outputs,
        outputs=[question_input, answer_output, latency_display, sources_count, date_range_display, sources_output, context_display, expansion_output, sentiment_chart_output]
    )


if __name__ == "__main__":
    demo.launch(debug=True, theme=fintech_theme, css=custom_css)
