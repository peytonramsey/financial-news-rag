FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py .
COPY graph.py .
COPY query_clarity.py .
COPY config_loader.py .
COPY config.yaml .
COPY sentiment_scorer.py .
COPY sector_classifier.py .
COPY ingest_curated.py .
COPY data/ data/

# Set environment variables for HuggingFace Spaces
ENV USE_HF_INFERENCE=true
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Expose port
EXPOSE 7860

# Run the application
CMD ["python", "app.py"]
