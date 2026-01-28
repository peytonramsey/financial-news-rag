"""
Gradio interface for Financial News RAG System.
Uses Ollama (local) or HuggingFace Inference API (deployed) for LLM.
Includes MLflow tracking for experiment logging.
"""

import gradio as gr
from gradio.themes.utils import colors, fonts, sizes
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import time
import json
import os

# LLM Backend Configuration
# Set USE_HF_INFERENCE=true for HuggingFace Spaces deployment
USE_HF_INFERENCE = os.getenv("USE_HF_INFERENCE", "true").lower() == "true"
HF_MODEL = "HuggingFaceH4/zephyr-7b-beta"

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
VECTORSTORE_DIR = "data/vectorstore"
OLLAMA_MODEL = "phi3:mini"
NUM_RESULTS = 5
MLFLOW_EXPERIMENT = "financial-news-rag"

# Set up MLflow (if enabled)
if ENABLE_MLFLOW:
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def llm_generate(prompt: str, stream: bool = False):
    """
    Unified LLM interface - uses Ollama locally or HF Inference API when deployed.
    Uses chat_completion API for better compatibility and reliability.
    """
    messages = [{"role": "user", "content": prompt}]

    if USE_HF_INFERENCE:
        # HuggingFace Inference API (chat_completion)
        if stream:
            def hf_stream():
                for chunk in hf_client.chat_completion(
                    messages=messages,
                    max_tokens=500,
                    stream=True
                ):
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield {"content": chunk.choices[0].delta.content}
            return hf_stream()
        else:
            response = hf_client.chat_completion(messages=messages, max_tokens=500)
            return response.choices[0].message.content
    else:
        # Ollama local
        if stream:
            def ollama_stream():
                for chunk in ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=messages,
                    stream=True
                ):
                    yield {"content": chunk["message"]["content"]}
            return ollama_stream()
        else:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=messages
            )
            return response["message"]["content"]


def load_vectorstore():
    """Load the ChromaDB vector store."""
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    vectorstore = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings
    )
    return vectorstore


def get_index_stats():
    """Get statistics about the index."""
    try:
        with open("data/articles.json", "r", encoding="utf-8") as f:
            articles = json.load(f)

        num_articles = len(articles)
        sources = set(a.get("source", "Unknown") for a in articles)

        # Get date range
        dates = [a.get("published_date", "")[:10] for a in articles if a.get("published_date")]
        dates = sorted([d for d in dates if d])
        date_range = f"{dates[0]} to {dates[-1]}" if dates else "Unknown"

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


def format_sources(docs_with_scores) -> str:
    """Format source documents for display."""
    sources = []
    seen = set()

    for doc, score in docs_with_scores:
        meta = doc.metadata
        url = meta.get("url", "")

        if url in seen:
            continue
        seen.add(url)

        # Convert distance to similarity percentage
        similarity = max(0, (1 - score / 2)) * 100

        source_str = f"**{meta.get('title', 'No Title')}**\n"
        source_str += f"- Source: {meta.get('source', 'Unknown')}\n"
        source_str += f"- Date: {meta.get('published_date', 'Unknown')[:10]}\n"
        source_str += f"- Relevance: {similarity:.0f}%\n"
        source_str += f"- [Read Article]({url})"
        sources.append(source_str)

    return "\n\n---\n\n".join(sources)


def count_unique_sources(docs) -> tuple[int, list]:
    """Count unique sources and return source names."""
    seen_urls = set()
    source_names = []
    for doc, score in docs:
        url = doc.metadata.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_names.append(doc.metadata.get("source", "Unknown"))
    return len(seen_urls), source_names


def expand_query(original_query: str) -> dict:
    """
    Automatically expand query with related financial terms.
    Uses LLM to suggest related search terms for better retrieval.
    """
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


def answer_question(question: str, num_sources_slider: int, enable_expansion: bool):
    """Process a question and return answer with detailed metrics."""

    if not question.strip():
        yield "", "", "", "", "", "", ""
        return

    try:
        start_time = time.time()

        # Optionally expand query with related terms
        if enable_expansion:
            yield "Expanding query...", "", "", "", "", "", ""
            expansion = expand_query(question)
            expanded_terms = expansion['expanded_terms']
            search_query = expansion['full_query']
        else:
            expanded_terms = "(disabled)"
            search_query = question

        # Retrieval with scores
        retrieval_start = time.time()
        docs_with_scores = vectorstore.similarity_search_with_score(search_query, k=num_sources_slider)
        retrieval_time = (time.time() - retrieval_start) * 1000

        # Build context
        context = "\n\n---\n\n".join([doc.page_content for doc, score in docs_with_scores])
        num_sources, source_names = count_unique_sources(docs_with_scores)

        # Get date range from retrieved docs
        doc_dates = [doc.metadata.get("published_date", "")[:10] for doc, score in docs_with_scores]
        doc_dates = sorted([d for d in doc_dates if d])
        doc_date_range = f"{doc_dates[0]} to {doc_dates[-1]}" if len(doc_dates) >= 2 else (doc_dates[0] if doc_dates else "N/A")

        # Create prompt
        prompt = f"""You are a helpful financial news analyst. Use the following news article excerpts to answer the question.
If you cannot answer based on the provided context, say so clearly.

Context from news articles:
{context}

Question: {question}

Provide a clear answer based on the news articles, providing accurate information."""

        # Stream status
        yield "Analyzing...", "", "", "", "", "", expanded_terms

        # LLM generation with unified interface
        llm_start = time.time()
        answer = ""
        stream = llm_generate(prompt, stream=True)

        for chunk in stream:
            answer += chunk["content"]
            yield answer, "", "", "", "", "", expanded_terms

        llm_time = (time.time() - llm_start) * 1000
        total_time = (time.time() - start_time) * 1000
        unique_outlets = len(set(source_names))

        # Log to MLflow (if enabled)
        model_name = HF_MODEL if USE_HF_INFERENCE else OLLAMA_MODEL
        if ENABLE_MLFLOW:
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

        # Format outputs
        latency_str = f"{total_time/1000:.1f}s"
        sources_str = f"{num_sources} articles from {unique_outlets} outlets"
        sources_detail = format_sources(docs_with_scores)

        yield answer, latency_str, sources_str, doc_date_range, sources_detail, context, expanded_terms

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        if not USE_HF_INFERENCE:
            error_msg += "\n\nMake sure Ollama is running with: `ollama serve`"
        yield error_msg, "", "", "", "", "", ""


def clear_outputs():
    """Clear all outputs."""
    return "", "", "", "", "", "", "", ""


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
    # Financial News RAG Analyst

    Answers questions about recent market news by retrieving and synthesizing
    information from 1,500+ articles across CNBC, Bloomberg, MarketWatch, Seeking Alpha, and 10+ other sources.

    **Powered by:** Retrieval Augmented Generation (RAG) + {llm_name} + ChromaDB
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
                    ["How are tech company earnings performing?"],
                    ["What are analysts saying about interest rates?"],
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

            # Query metrics
            with gr.Row():
                latency_display = gr.Textbox(label="Response Time", interactive=False, scale=1, max_lines=2, elem_id="metric-latency")
                sources_count = gr.Textbox(label="Sources Used", interactive=False, scale=1, max_lines=2, elem_id="metric-sources")
                date_range_display = gr.Textbox(label="Date Range", interactive=False, scale=1, max_lines=3, elem_id="metric-daterange")

            # Source breakdown
            with gr.Accordion("Source Details & Citations", open=True):
                sources_output = gr.Markdown()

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
        1. **Ingestion:** Finnhub API + NewsAPI → 1,500+ articles from 15+ sources
        2. **Chunking:** RecursiveCharacterTextSplitter (1000 chars, 100 overlap)
        3. **Embedding:** sentence-transformers/all-MiniLM-L6-v2 (384 dims)
        4. **Storage:** ChromaDB with cosine similarity search
        5. **Query Expansion:** LLM-generated related terms (optional, toggle in Advanced Options)
        6. **Retrieval:** Top-K semantic search (configurable K)
        7. **Synthesis:** {LLM_BACKEND}
        8. **Post-processing:** Source attribution + relevance scoring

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
        outputs=[answer_output, latency_display, sources_count, date_range_display, sources_output, context_display, expansion_output]
    )

    question_input.submit(
        fn=answer_question,
        inputs=[question_input, num_sources_slider, enable_expansion_checkbox],
        outputs=[answer_output, latency_display, sources_count, date_range_display, sources_output, context_display, expansion_output]
    )

    clear_btn.click(
        fn=clear_outputs,
        outputs=[question_input, answer_output, latency_display, sources_count, date_range_display, sources_output, context_display, expansion_output]
    )


if __name__ == "__main__":
    demo.launch(debug=True, theme=fintech_theme, css=custom_css)
