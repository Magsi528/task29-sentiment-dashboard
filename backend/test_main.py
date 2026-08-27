"""
Task 29 Part D - functional tests for the backend API.
Run on your machine (needs the model downloaded, same as main.py):

    pip install pytest httpx --break-system-packages
    pytest test_main.py -v

These hit the real model (not mocked) since the whole point is to verify the
actual end-to-end behavior for the capstone's "functional testing" requirement.
"""
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_healthz():
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_analyze_positive():
    resp = client.post("/analyze", json={"text": "I absolutely loved this movie, it was fantastic!"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["label"] == "positive"
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["latency_ms"] > 0


def test_analyze_negative():
    resp = client.post("/analyze", json={"text": "This was a complete waste of time, terrible experience."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["label"] == "negative"


def test_analyze_empty_text_rejected():
    resp = client.post("/analyze", json={"text": ""})
    assert resp.status_code == 422  # pydantic min_length validation


def test_analyze_whitespace_only_rejected():
    resp = client.post("/analyze", json={"text": "   "})
    assert resp.status_code == 400  # caught in the handler after strip()


def test_analyze_missing_field():
    resp = client.post("/analyze", json={})
    assert resp.status_code == 422


def test_analyze_too_long_rejected():
    resp = client.post("/analyze", json={"text": "x" * 6000})
    assert resp.status_code == 422  # exceeds max_length=5000


def test_analyze_batch_basic():
    resp = client.post("/analyze-batch", json={"texts": ["great product!", "awful, do not buy"]})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 2
    assert data["positive_count"] + data["negative_count"] == 2


def test_analyze_batch_empty_list_rejected():
    resp = client.post("/analyze-batch", json={"texts": []})
    assert resp.status_code == 422  # pydantic min_length on the list


def test_analyze_batch_all_whitespace_rejected():
    resp = client.post("/analyze-batch", json={"texts": ["   ", "  "]})
    assert resp.status_code == 400


def test_analyze_batch_over_limit_rejected():
    resp = client.post("/analyze-batch", json={"texts": ["text"] * 201})
    assert resp.status_code == 422  # exceeds max_length=200 on the list
