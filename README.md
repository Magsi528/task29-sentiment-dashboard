# Sentiment Analysis Dashboard — Task 29 Capstone

End-to-end sentiment analysis app: paste text or upload a CSV, get positive/negative
predictions with confidence scores, via a pretrained DistilBERT model served through
a FastAPI backend and a Streamlit dashboard.

**Live app:** https://task29-sentiment-dashboard.streamlit.app
**Repo:** https://github.com/Magsi528/task29-sentiment-dashboard

## Project overview

- **Model**: `distilbert-base-uncased-finetuned-sst-2-english` (pretrained, binary
  sentiment), benchmarked against a TF-IDF + Logistic Regression baseline. See
  `PartA_Planning.md` for scope/justification and `PartB_Report.md` for full eval
  results (DistilBERT 88.95% test accuracy vs baseline's 86.90%).
- **Backend**: FastAPI (`backend/main.py`) — `/analyze`, `/analyze-batch`, `/healthz`.
- **Frontend**: Streamlit (`frontend/app.py`) — talks to the backend over HTTP.
- **Deployment**: GitHub + Streamlit Community Cloud (`deployment/`) — a single-process
  version of the dashboard that calls the model directly (see "Deployment notes" below
  for why, and for how the deployment platform changed mid-project).

## Repo structure
model.py # shared sentiment model logic
prep_data.py # builds train/val/test splits from IMDB data
baseline_model.py # TF-IDF + LogisticRegression baseline
eval_pretrained.py # DistilBERT eval + before/after comparison
backend/
main.py # FastAPI app
test_main.py # functional tests (pytest)
requirements.txt
frontend/
app.py # Streamlit dashboard (calls backend over HTTP)
requirements.txt
deployment/
app.py # Streamlit Cloud version (calls model.py directly)
model.py # copy of the shared model module
README.md # notes on the deployment simplification
requirements.txt


## Setup & running locally (two-tier: backend + frontend)

Requires Python 3.10+.

1. Install backend deps and start the API:

cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

   First run downloads the model from Hugging Face Hub (~260MB) — needs internet
   access. Check it's up at http://localhost:8000/healthz.

2. In a second terminal, install frontend deps and start the dashboard:

cd frontend
pip install -r requirements.txt
streamlit run app.py

   Opens at http://localhost:8501.

3. Run the tests (optional but recommended):

cd backend
pip install pytest httpx
pytest test_main.py -v


## Reproducing the model evaluation (Part B)

python prep_data.py # builds train.csv / val.csv / test.csv
python baseline_model.py # trains + evaluates the baseline
python eval_pretrained.py # evaluates DistilBERT + prints comparison + error analysis


## Deployment notes

**Platform note:** this project was originally planned for Hugging Face Spaces
(Streamlit SDK), chosen specifically to avoid Docker/CI-based deployment. Partway
through the project, Hugging Face Spaces' free tier changed to Static-only hosting
(no Streamlit, Gradio, or Docker SDKs without a paid plan) — discovered while
attempting the deployment step. The project pivoted the same day to **GitHub +
Streamlit Community Cloud**, which is purpose-built for Streamlit apps, free, and
needed no changes to the app code itself — only a repo push and a few clicks on
share.streamlit.io.

The deployed app runs a **single-process** version of the dashboard
(`deployment/app.py`) that imports the model directly, instead of running a
separate FastAPI backend alongside Streamlit. This is a deliberate trade-off: a
free hosting tier runs one process, and getting two long-running servers (uvicorn
+ streamlit) reliably supervised in one environment was exactly the kind of extra
complexity that caused unresolved issues on an earlier internship task — not
worth the risk on a tight deadline for a capstone deliverable. The real two-tier
client/server architecture (separate backend API + frontend) is what's used
locally and is what satisfies the project's backend API requirement; the deployed
demo is functionally identical (same `model.py` logic) but simplified for hosting
constraints.

To deploy it yourself:
1. Push this repo to GitHub (public).
2. Go to share.streamlit.io, sign in with GitHub, click "New app".
3. Select the repo/branch, set the main file path to `deployment/app.py`.
4. Deploy — it installs from `deployment/requirements.txt` automatically.

## Environment variables

- `API_URL` (frontend only, optional): overrides the backend URL the Streamlit app
  calls. Defaults to `http://localhost:8000`.