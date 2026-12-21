# Sentiment scoring for financial news using FinBERT

# pyrefly: ignore [missing-import]
# pyrefly: ignore [missing-import]
import numpy as np

# pyrefly: ignore [missing-import]
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config_loader import get_config

config = get_config()


class SentimentScorer:
    """Sentiment scorer using FinBERT model."""

    def __init__(self, model_name=None):
        if model_name is None:
            model_name = config.get('models', 'sentiment_model')

        print(f"Loading sentiment model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # FinBERT label mapping
        self.id2label = {0: "positive", 1: "negative", 2: "neutral"}
        print(f"Sentiment model loaded on {self.device}")

    def score_text(self, text, max_length=None):
        """Score sentiment of a single text."""
        if max_length is None:
            max_length = config.get('models', 'max_length')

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

    def score_article(self, article_text):
        """Score sentiment of a full article."""
        return self.score_text(article_text)

    def score_batch(self, texts, batch_size=None):
        """Score multiple texts in batches for efficiency."""
        if batch_size is None:
            batch_size = config.get('batch', 'sentiment_batch_size')

        max_length = config.get('models', 'max_length')
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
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
