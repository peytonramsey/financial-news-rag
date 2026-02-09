---
title: Financial News RAG Analyst
colorFrom: emerald
colorTo: teal
sdk: docker
pinned: false
license: mit
---

# Financial News RAG Analyst

Ask questions about recent financial news and get answers backed by real articles. Built this for my MS Business Analytics portfolio to show end-to-end RAG implementation with proper evaluation.

## What it does

You ask a question like "What are the risks to tech stocks?" and the system:
1. Searches 250 curated financial news articles using semantic search
2. Finds the 5 most relevant articles
3. Runs them through FinBERT to analyze sentiment (positive/negative/neutral)
4. Generates an answer using Llama-3.1-8B that references the actual articles
5. Shows you exactly which articles were used and their sentiment

The whole thing takes about 3-5 seconds.

## Tech

- **Data**: Finnhub API → 250 articles after multi-stage filtering (removes duplicates, press releases, etc.)
- **Search**: ChromaDB with all-MiniLM-L6-v2 embeddings (384-dim)
- **Sentiment**: FinBERT fine-tuned on financial text
- **Generation**: Llama-3.1-8B-Instruct via SambaNova
- **Frontend**: Gradio with custom theme

## Try these queries

- "What are the main risks to tech stocks?"
- "What is the Federal Reserve doing about inflation?"
- "How are tech company earnings performing?"
- "Is there optimism about semiconductor stocks?"

## Why this is useful

Financial professionals wade through thousands of articles daily. This cuts research time from 30+ minutes to under 5 seconds while showing sources and sentiment. The ablation study in my technical paper shows 250 articles hits optimal performance (42% relevance at 11ms latency).

## Run it locally

```bash
git clone https://huggingface.co/spaces/peytonramsey/financial-news-analyst-rag
cd financial-news-analyst-rag
pip install -r requirements.txt

# Set your API keys
echo "FINNHUB_API_KEY=your_key" > .env
echo "HF_TOKEN=your_token" >> .env

# Run ingestion (one time)
python ingest_curated.py

# Start the app
python app.py
```

## Project structure

```
ingest_curated.py    → Fetch articles, filter, enrich, build vectorstore
sentiment_scorer.py  → FinBERT sentiment analysis
sector_classifier.py → Classify articles by sector (Tech, Finance, etc.)
app.py               → Gradio interface + RAG query pipeline
config.yaml          → All parameters (article count, model names, etc.)
```

## Notes

- Data refreshes manually (run `ingest_curated.py` weekly)
- Covers 50 priority tickers across 6 sectors
- Articles from last 90 days
- LLM responses are streamed token-by-token
- Full technical paper available in repo

Built as part of my MS Business Analytics program. Check the paper for methodology, ablation studies, and evaluation results.