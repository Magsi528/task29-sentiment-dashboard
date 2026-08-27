"""
Task 29 Part C - backend API
Kept deliberately simple: model loads once at import time via model.py, no
lifespan/singleton pattern (that's what caused the unexplained latency issue
in Task 28). Run with:

    pip install fastapi uvicorn transformers torch pydantic --break-system-packages
    uvicorn main:app --reload --port 8000

Then test at http://localhost:8000/docs
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import analyze_text, analyze_batch, load_model

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Sentiment Analysis API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("loading model...")
load_model()
print("model loaded.")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class AnalyzeResponse(BaseModel):
    label: str
    confidence: float
    latency_ms: float


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=200)


class BatchItem(BaseModel):
    text: str
    label: str
    confidence: float


class BatchResponse(BaseModel):
    results: list[BatchItem]
    positive_count: int
    negative_count: int
    latency_ms: float


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text cannot be empty")

    t0 = time.time()
    result = analyze_text(text)
    latency = (time.time() - t0) * 1000

    return AnalyzeResponse(**result, latency_ms=round(latency, 1))


@app.post("/analyze-batch", response_model=BatchResponse)
def analyze_batch_endpoint(req: BatchRequest):
    texts = [t.strip() for t in req.texts if t.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="no non-empty texts provided")

    t0 = time.time()
    results = analyze_batch(texts)
    latency = (time.time() - t0) * 1000

    pos_count = sum(1 for r in results if r["label"] == "positive")

    return BatchResponse(
        results=[BatchItem(**r) for r in results],
        positive_count=pos_count,
        negative_count=len(results) - pos_count,
        latency_ms=round(latency, 1),
    )
