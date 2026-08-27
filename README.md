# Sentiment Analysis Dashboard — Task 29 Capstone

End-to-end sentiment analysis app: paste text or upload a CSV, get positive/negative
predictions with confidence scores, via a pretrained DistilBERT model served through
a FastAPI backend and a Streamlit dashboard.

## Project overview

- **Model**: `distilbert-base-uncased-finetuned-sst-2-english` (pretrained, binary
  sentiment), benchmarked against a TF-IDF + Logistic Regression baseline. See
  `PartA_Planning.md` for scope/justification and the Part B report for full eval
  results.
- **Backend**: FastAPI (`backend/main.py`) — `/analyze`, `/analyze-batch`, `/healthz`.
- **Frontend**: Streamlit (`frontend/app.py`) — talks to the backend over HTTP.
- **Deployment**: Hugging Face Spaces (`deployment/`) — a single-process version of
  the dashboard that calls the model directly (see "Deployment notes" below for why).

## Repo structure

```
model.py                    # shared sentiment model logic
prep_data.py                # builds train/val/test splits from IMDB data
baseline_model.py           # TF-IDF + LogisticRegression baseline
eval_pretrained.py          # DistilBERT eval + before/after comparison
backend/
  main.py                   # FastAPI app
  test_main.py              # functional tests (pytest)
  requirements.txt
frontend/
  app.py                    # Streamlit dashboard (calls backend over HTTP)
  requirements.txt
deployment/
  app.py                    # HF Spaces version (calls model.py directly)
  model.py                  # copy of the shared model module
  README.md                 # HF Spaces config (YAML frontmatter)
  requirements.txt
```

## Setup & running locally (two-tier: backend + frontend)

Requires Python 3.10+.

1. Install backend deps and start the API:
   ```
   cd backend
   pip install -r requirements.txt
   uvicorn main:app --reload --port 8000
   ```
   First run downloads the model from Hugging Face Hub (~260MB) — needs internet
   access. Check it's up at http://localhost:8000/healthz.

2. In a second terminal, install frontend deps and start the dashboard:
   ```
   cd frontend
   pip install -r requirements.txt
   streamlit run app.py
   ```
   Opens at http://localhost:8501.

3. Run the tests (optional but recommended):
   ```
   cd backend
   pip install pytest httpx
   pytest test_main.py -v
   ```

## Reproducing the model evaluation (Part B)

```
python prep_data.py         # builds train.csv / val.csv / test.csv
python baseline_model.py    # trains + evaluates the baseline
python eval_pretrained.py   # evaluates DistilBERT + prints comparison + error analysis
```

## Deployment notes

The hosted HF Space (`deployment/`) runs a **single-process** version of the
dashboard that imports the model directly, instead of running a separate FastAPI
backend alongside Streamlit. This is a deliberate trade-off: a free HF Space runs
one process, and getting two long-running servers (uvicorn + streamlit) reliably
supervised inside one Space container was exactly the kind of extra complexity that
caused unresolved issues on an earlier internship task — not worth the risk on a
tight deadline for a capstone deliverable. The real two-tier client/server
architecture (separate backend API + frontend) is what's used locally and is what
satisfies the project's backend API requirement; the deployed demo is functionally
identical (same `model.py` logic) but simplified for hosting constraints.

To deploy the Space yourself:
1. Create a new Space on huggingface.co (SDK: Streamlit).
2. Push the contents of `deployment/` to the Space's git repo.
3. It builds and runs automatically — no Docker or CI/CD needed.

## Environment variables

- `API_URL` (frontend only, optional): overrides the backend URL the Streamlit app
  calls. Defaults to `http://localhost:8000`.
