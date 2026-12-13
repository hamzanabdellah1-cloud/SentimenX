"""
inference.py
-------------
Loads the persisted best model + TF-IDF vectorizer and exposes a clean
predict() method used by the Flask API and any batch script.

The confidence score works differently depending on the model type:
  - Models with predict_proba (Naive Bayes, Logistic Regression, RF):
    confidence = max(P(positive), P(negative))
  - LinearSVC (no native predict_proba):
    confidence is derived from the decision_function margin via a
    logistic (sigmoid) transform: σ(|margin|).
    This gives a value in (0.5, 1.0) that reflects how far the point
    is from the decision boundary — larger margin = more confident.
    NOTE: this is an approximation, not a calibrated probability.
"""

import json
import math
import os
import sys

import joblib

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from preprocessing import clean_text

MODELS_DIR = os.path.join(_HERE, "..", "models")


class SentimentPredictor:
    def __init__(self, models_dir: str = MODELS_DIR):
        model_path      = os.path.join(models_dir, "best_model.joblib")
        vectorizer_path = os.path.join(models_dir, "vectorizer.joblib")
        metadata_path   = os.path.join(models_dir, "model_metadata.json")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "No trained model found at models/best_model.joblib\n"
                "Run 'python src/train.py' first."
            )

        self.model      = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

        with open(metadata_path) as f:
            self.metadata = json.load(f)

        self.model_name    = self.metadata.get("best_model", "unknown")
        self.dataset_mode  = self.metadata.get("dataset_mode", "unknown")
        self.supports_proba = hasattr(self.model, "predict_proba")

    def predict(self, raw_text: str) -> dict:
        cleaned  = clean_text(raw_text)
        features = self.vectorizer.transform([cleaned])
        pred     = int(self.model.predict(features)[0])
        label    = "positive" if pred == 1 else "negative"

        if self.supports_proba:
            proba      = self.model.predict_proba(features)[0]
            confidence = float(max(proba))
        else:
            margin     = float(self.model.decision_function(features)[0])
            confidence = 1 / (1 + math.exp(-abs(margin)))

        return {
            "review":       raw_text,
            "cleaned_text": cleaned,
            "sentiment":    label,
            "confidence":   round(confidence, 4),
            "model_used":   self.model_name,
            "dataset_mode": self.dataset_mode,
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]


if __name__ == "__main__":
    predictor = SentimentPredictor()
    print(f"Model loaded: {predictor.model_name} | Dataset: {predictor.dataset_mode}\n")

    samples = [
        "This film completely exceeded my expectations. The acting was superb!",
        "Terrible movie. Waste of 2 hours, the plot made absolutely no sense.",
        "Not bad at all, actually quite enjoyable for what it is.",
        "The visuals were stunning but the story was painfully boring.",
        "<br />I don't know what all the fuss is about, honestly disappointing.",
    ]
    for s in samples:
        r = predictor.predict(s)
        bar = "▲" if r["sentiment"] == "positive" else "▼"
        print(f"{bar} {r['sentiment'].upper():8s} ({r['confidence']:.0%}) | {s[:70]}")
