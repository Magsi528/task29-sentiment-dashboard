"""
Shared sentiment model logic - used by backend/main.py (local FastAPI backend)
and deployment/app.py (single-process HF Spaces version). Keeping this in one
place means the API and the deployed demo can never drift out of sync on how
predictions are made.
"""
from transformers import pipeline

_model = None


def load_model():
    global _model
    if _model is None:
        _model = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
            max_length=512,
        )
    return _model


def analyze_text(text: str) -> dict:
    model = load_model()
    result = model(text)[0]
    return {
        "label": "positive" if result["label"] == "POSITIVE" else "negative",
        "confidence": round(result["score"], 4),
    }


def analyze_batch(texts: list[str]) -> list[dict]:
    model = load_model()
    raw = model(texts, batch_size=16)
    return [
        {
            "text": t,
            "label": "positive" if r["label"] == "POSITIVE" else "negative",
            "confidence": round(r["score"], 4),
        }
        for t, r in zip(texts, raw)
    ]
