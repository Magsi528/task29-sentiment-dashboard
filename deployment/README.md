# Sentiment Analysis Dashboard — Deployed Version

Paste text or upload a CSV of reviews/comments and get instant sentiment
predictions (positive/negative) with confidence scores, powered by a pretrained
DistilBERT model (`distilbert-base-uncased-finetuned-sst-2-english`).

This is the version deployed on Streamlit Community Cloud — a simplified
single-process app that calls the model directly (`app.py` + `model.py`), rather
than the two-tier FastAPI + Streamlit setup used locally.

See the main project README (one level up) for the full architecture,
evaluation results, local setup instructions, and why this deployed version is
structured differently from the local one.