---
title: Financial News RAG Analyst
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: docker
pinned: false
license: mit
---

# Financial News RAG Analyst

A Retrieval-Augmented Generation (RAG) system for answering questions about financial news.

## Features

- **Semantic Search**: Finds relevant news articles using vector similarity search
- **Sentiment Analysis**: FinBERT-powered sentiment analysis (positive/negative/neutral) by sector
- **Query Expansion**: Optionally expands queries with related financial terms for better retrieval
- **Source Citations**: Shows which articles were used to generate each answer with sentiment labels
- **Sector Classification**: Automatic categorization into Technology, Financial, Healthcare, Energy, Consumer, and General Market
- **Configurable Retrieval**: Adjust the number of sources retrieved per query

## Tech Stack

- **LLM**: Mistral-7B-Instruct via HuggingFace Inference API
- **Sentiment Analysis**: FinBERT (ProsusAI/finbert)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector Store**: ChromaDB
- **UI**: Gradio
- **Data Source**: Curated financial news from Finnhub API (50+ articles with smart filtering)

## How It Works

1. Your question is embedded using sentence-transformers
2. ChromaDB finds the most relevant article chunks
3. Mistral-7B synthesizes an answer from the retrieved context
4. Sources are displayed with relevance scores and sentiment analysis

## Example Questions

- "What are the main risks to tech stocks?"
- "What is the Federal Reserve doing about inflation?"
- "How are tech company earnings performing?"
- "What are analysts saying about interest rates?"

## Local Development

```bash
# Clone the repo
git clone https://huggingface.co/spaces/YOUR_USERNAME/financial-news-rag

# Install dependencies
pip install -r requirements.txt

# Run with Ollama (local)
export USE_HF_INFERENCE=false
python app.py

# Run with HuggingFace Inference API
export USE_HF_INFERENCE=true
python app.py
```

## Architecture

```
Query → [Query Expansion (optional)] → Embedding → ChromaDB Search → Context Assembly → LLM → Answer
```
