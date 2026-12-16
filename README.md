---
title: Financial News RAG Analyst
colorFrom: green
colorTo: gray
sdk: docker
pinned: false
license: mit
---

# Financial News RAG Analyst

Ask a question about recent financial news and get an answer grounded in real, cited
articles, not a general-purpose chat completion. Built as an end-to-end retrieval-augmented
generation (RAG) service: ingestion pipeline, vector store, sentiment/sector enrichment, and
a Gradio front end, containerized and deployed to Hugging Face Spaces.

**Live demo:** https://huggingface.co/spaces/peytonramsey/financial-news-analyst-rag
(Spaces sleep after inactivity, so the first request after a while may take ~30s to wake it up.)

## How it works

**Ingestion (`ingest_curated.py`, offline / scheduled)**
1. Pull general market news and per-ticker news from the [Finnhub](https://finnhub.io) API
   for ~33 priority tickers across 5 sectors (Tech, Finance, Healthcare, Energy, Consumer).
2. Run articles through a multi-stage quality funnel: source blocklist (press-release mills,
   aggregators), minimum content/title length, spam-keyword filter, recency cutoff, then
   fuzzy-title deduplication and quality-score ranking.
3. Select a sector-balanced set (100 articles by default, per `config.yaml`) so no single
   sector dominates the index.
4. Score each article's sentiment with FinBERT (`ProsusAI/finbert`) and assign a sector
   label (ticker lookup, falling back to keyword matching).
5. Chunk each article (`RecursiveCharacterTextSplitter`, 1000 chars / 100 overlap) and embed
   the chunks with `sentence-transformers/all-MiniLM-L6-v2` (384-dim).
6. Persist chunks + metadata (source, URL, publish timestamp, sentiment, sector) into a
   **ChromaDB** collection on disk (`data/vectorstore/`).

**Retrieval + generation (`app.py` + `graph.py`, on every query)**

Retrieval, adaptive retry, sentiment summarization, and prompt assembly are orchestrated by
a **LangGraph** `StateGraph` (`graph.py`); `app.py` streams the actual LLM tokens once the
graph hands back a finished prompt.

1. A user question comes in through the Gradio UI along with a date-range filter (last
   week / 2 weeks / month), and is attached to that browser session's LangGraph thread.
   **Clarity gate** (`query_clarity.py`): before anything else runs, the question is
   scored 0-100 for clarity with plain-Python heuristics (does it name a company, sector, or
   topic; is it actually asking something; does it have enough substance; is it filler or
   gibberish). Below the threshold (`query_clarity.min_score`, default 80) the app replies
   with a one-sentence clarification request and skips retrieval and the LLM entirely, so
   vague input like "stocks?" costs zero tokens. Short follow-ups ("what about energy?")
   get extra credit once the conversation has an answered turn. The UI says so up front:
   clarity is key.
2. **Query contextualization**: if the conversation has prior turns, the question is
   rewritten into a standalone search query using recent chat history (e.g. "what about
   their earnings?" → "What are Apple's recent earnings?"); first turns skip this at no
   extra cost.
3. **Retrieval**: the (possibly rewritten) query is embedded and run against ChromaDB
   (`similarity_search_with_score`) with a metadata filter on `published_timestamp`,
   returning the top-k (5, configurable) most similar chunks.
4. **Adaptive retry**: if the best match is weak, the graph widens the date filter to the
   next tier (Last Week → Last 2 Weeks → Last Month) and retries retrieval once, instead of
   silently answering off thin evidence. A question already scoped to "Last Month" is never
   second-guessed.
5. Sentiment across the retrieved set is aggregated into a short interpretive summary
   (e.g. "broadly optimistic", "mixed with no clear directional bias").
6. The retrieved chunks are assembled into a context block where every chunk is prefixed
   with an attribution header (`[Article N | Source | Date | Sentiment]`) so the model can
   cite what it used.
7. A prompt combining the sentiment summary, attributed context, and the user's literal
   question is sent to an instruction-tuned Llama 3.1 model
   (`meta-llama/Llama-3.1-70B-Instruct` by default, see `config.yaml`) via the Hugging Face
   serverless Inference API, and streamed back token-by-token. The finished answer is then
   written back into the LangGraph thread so later follow-ups can reference it.
8. The UI is two columns: the chat on the left, the evidence on the right. As soon as
   retrieval finishes (before the answer starts streaming) the Sources panel fills with the
   question being answered, a sentiment bar for the retrieved articles, and one card per
   source (outlet, date, sentiment badge, relevance score, link to the original article),
   with the raw retrieved context in a collapsible section underneath. Every claim in the
   answer can be checked against what the model actually saw. Before the first question the
   panel shows sentiment by sector across the whole index, and a "New chat" button starts a
   fresh thread when you want to change topics.

Swapping `USE_HF_INFERENCE=false` runs the same pipeline against a local
[Ollama](https://ollama.com) model (`phi3:mini` by default) instead of the HF Inference API.
Useful for offline development.

## Stack

| Layer | Technology |
|---|---|
| News source | [Finnhub](https://finnhub.io) API |
| Chunking / vector store wrappers | LangChain (`langchain-text-splitters`, `langchain-community`) |
| Orchestration | LangGraph (`StateGraph`, conditional edges, `MemorySaver` checkpointing) — see `graph.py` |
| Vector database | ChromaDB (persistent, on-disk) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Sentiment | FinBERT (`ProsusAI/finbert`, via `transformers`) |
| Generation | Llama 3.1 via Hugging Face serverless Inference (or local Ollama) |
| UI | Gradio |
| Ingestion scheduling | GitHub Actions (`.github/workflows/weekly-ingest.yml`) |
| Deployment | Docker container on Hugging Face Spaces |

<<<<<<< HEAD
=======
Everything above is actually wired up in the code. Nothing here is aspirational.

>>>>>>> e470ab9 (add LangGraph orchestration and rule-based query clarity gate)
## Run it locally

```bash
git clone https://github.com/peytonramsey/financial-news-rag.git
cd financial-news-rag
pip install -r requirements.txt

# Secrets (never commit this file)
echo "FINNHUB_API_KEY=your_finnhub_key" > .env
echo "HF_TOKEN=your_huggingface_token" >> .env

# Build the index (fetches news, filters, scores sentiment, writes data/vectorstore/)
python ingest_curated.py

# Start the app
python app.py
```

The app reads `USE_HF_INFERENCE` (default `true`) to pick between the HF Inference API and a
local Ollama model. See `config.yaml` for model names and every other tunable parameter
(article count, chunk size, filtering thresholds, sector quotas).

## Run it with Docker

The Dockerfile copies `data/` into the image, so build the index locally first:

```bash
python ingest_curated.py   # populates data/ (requires FINNHUB_API_KEY)

docker build -t financial-news-rag .
docker run -p 7860:7860 -e HF_TOKEN=your_huggingface_token financial-news-rag
```

Then open http://localhost:7860. This is the same image Hugging Face Spaces builds and
runs in production (`sdk: docker` in the frontmatter above).

## Keeping the index fresh

`.github/workflows/weekly-ingest.yml` runs `ingest_curated.py` every Monday (and on manual
dispatch) using a `FINNHUB_API_KEY` repo secret, then force-pushes the refreshed `data/`
directory directly to the Hugging Face Space's git remote using an `HF_TOKEN` secret, so the
GitHub repo stays the source of truth for code, and the Space always serves the latest index
without a manual deploy step.

## Project structure

```
ingest_curated.py    → Fetch, filter, enrich, chunk, and index articles into ChromaDB
sentiment_scorer.py  → FinBERT sentiment scoring
sector_classifier.py → Ticker/keyword-based sector classification
query_clarity.py      → Rule-based query clarity scoring (no LLM); gates vague questions
graph.py              → LangGraph orchestration: contextualize → retrieve → grade/retry →
                         summarize sentiment → build prompt
app.py                → Gradio UI + LLM streaming (invokes graph.py for everything upstream
                         of the final prompt)
config_loader.py      → Thin YAML config accessor
config.yaml            → All tunables (models, filtering thresholds, sector quotas, etc.)
Dockerfile             → Production container definition (used by HF Spaces)
tests/                 → Unit tests for ingestion, retrieval, graph orchestration, query clarity,
                         and answer grounding
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

`.github/workflows/ci.yml` runs the same suite on every push and pull request.

## Notes

- `data/` (articles + vector store) is generated by `ingest_curated.py` and is **not**
  committed to this repo (see `.gitignore`). Nothing in this repo requires secrets to be
  present to read the source; `FINNHUB_API_KEY` and `HF_TOKEN` are only needed to actually
  run ingestion or generation.
- Article corpus size, sector quotas, filtering thresholds, chunk size, and model names are
  all controlled from `config.yaml`, not hardcoded.
