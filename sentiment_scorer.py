"""
Sentiment scoring module for financial news articles.
Uses FinBERT for finance-specific sentiment analysis.
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
from typing import Dict, List


class SentimentScorer:
    """
    Sentiment scorer using FinBERT model.
    Provides positive/negative/neutral sentiment classification for financial text.
    """

    def __init__(self, model_name: str = "ProsusAI/finbert"):
        """
        Initialize the sentiment scorer with FinBERT.

        Args:
            model_name: HuggingFace model identifier (default: ProsusAI/finbert)
        """
        print(f"Loading sentiment model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # FinBERT label mapping
        self.id2label = {0: "positive", 1: "negative", 2: "neutral"}
        print(f"Sentiment model loaded on {self.device}")

    def score_text(self, text: str, max_length: int = 512) -> Dict[str, float]:
        """
        Score sentiment of a single text.

        Args:
            text: Text to analyze
            max_length: Maximum token length (FinBERT max is 512)

        Returns:
            Dictionary with sentiment scores:
            {
                'label': 'positive'|'negative'|'neutral',
                'score': 0.85,  # confidence of predicted label
                'positive': 0.85,
                'negative': 0.10,
                'neutral': 0.05
            }
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(self.device)

        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

        # Convert to numpy
        scores = predictions[0].cpu().numpy()

        # Get predicted label
        predicted_idx = np.argmax(scores)
        predicted_label = self.id2label[predicted_idx]
        predicted_score = float(scores[predicted_idx])

        return {
            'label': predicted_label,
            'score': predicted_score,
            'positive': float(scores[0]),
            'negative': float(scores[1]),
            'neutral': float(scores[2])
        }

    def score_article(self, article_text: str) -> Dict[str, float]:
        """
        Score sentiment of a full article.
        Truncates to first 512 tokens if needed.

        Args:
            article_text: Full article text

        Returns:
            Sentiment scores dictionary
        """
        # For very long articles, we could chunk and average
        # For now, we'll use the first 512 tokens (most important part)
        return self.score_text(article_text)

    def score_batch(self, texts: List[str], batch_size: int = 8) -> List[Dict[str, float]]:
        """
        Score multiple texts in batches for efficiency.

        Args:
            texts: List of texts to analyze
            batch_size: Number of texts to process at once

        Returns:
            List of sentiment score dictionaries
        """
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

            # Process each result
            for pred in predictions:
                scores = pred.cpu().numpy()
                predicted_idx = np.argmax(scores)

                results.append({
                    'label': self.id2label[predicted_idx],
                    'score': float(scores[predicted_idx]),
                    'positive': float(scores[0]),
                    'negative': float(scores[1]),
                    'neutral': float(scores[2])
                })

        return results
