# Task 29 - Capstone Project - Part A: Scope & Planning

## Problem Statement
Target user: anyone who wants a quick read on the sentiment (positive/negative) of a
piece of text - product review, tweet, comment, etc.

Core functionality: user pastes text into a dashboard, the app returns a sentiment
label + confidence score, and shows some aggregate stats/visuals if multiple texts
are analyzed.

Value: instant sentiment feedback without needing to read through everything manually.
Useful for e.g. skimming a batch of reviews or comments.

## Scope
In scope:
- Single-text sentiment analysis (positive/negative + confidence)
- Batch mode: paste multiple lines / upload a small CSV, get sentiment for each + a
  summary chart (pos vs neg counts, confidence distribution)
- Model comparison built into the eval (pretrained DistilBERT vs a classical baseline)
- REST API backend + Streamlit dashboard frontend
- Deployed on Hugging Face Spaces

Out of scope (to avoid scope creep with a 1-day deadline):
- Neutral class / multi-class sentiment (keeping it binary pos/neg, matches the
  pretrained model and the SST2/IMDB-style datasets)
- User accounts / auth (no login needed for a stateless text-in-sentiment-out tool)
- Real-time streaming / websockets
- Fine-tuning a model from scratch (using a pretrained model + baseline comparison
  instead - justified below)

## Stack
- Model/data layer: Hugging Face `transformers` pipeline with
  `distilbert-base-uncased-finetuned-sst-2-english` (pretrained, already proven to
  work locally in Task 28 Part A benchmarking) + scikit-learn TF-IDF + Logistic
  Regression as a classical baseline for comparison. Builds on Task 25/26 text
  classification work and Task 27's embeddings background.
- Backend: FastAPI (Python), single `/analyze` endpoint + `/healthz`. Simpler than
  Task 28's backend on purpose - that task's singleton/lifespan pattern introduced an
  unexplained latency blowup that was never resolved, so this keeps model loading at
  module level with no lifespan hooks.
- Frontend: Streamlit - built-in charting, minimal code, matches the assignment's own
  suggested "sentiment analysis dashboard" direction.
- Deployment: Hugging Face Spaces, Streamlit SDK (not Docker). No Dockerfile, no
  GitHub Actions, no CI/CD secrets - just push to the Space's git remote. Chosen
  specifically because Task 28's Docker+Actions pipeline was never verified working
  and there isn't time to debug that path again.

## Execution Plan
1. Part B: get eval dataset, run pretrained model + baseline on test set, compare,
   do error analysis (~1-1.5 hrs)
2. Part C: FastAPI backend wrapping the pretrained model, Streamlit frontend hitting
   it (~1-1.5 hrs)
3. Part D: manual test pass, bug fixes, deploy to HF Spaces, write README +
   architecture diagram (~1 hr)
4. Part E: slides + demo recording (~1 hr)

Dependencies: B must finish before C (need to know which model is "the" model
being served). Everything after that can move fast since there's no training loop
to wait on.

Risk areas:
- HF Hub unreachable from my sandbox (known issue from earlier tasks) -> mitigated by
  running the actual HF Spaces deploy and any HF-Hub-dependent scripts on Dawood's own
  machine, same as the established workflow.
- Deadline is tight (1 day) -> mitigated by avoiding anything unproven (Docker, CI/CD,
  training from scratch) and reusing only what's actually confirmed to work.

## Success Criteria
- Model: >=85% accuracy on the held-out test set (pretrained DistilBERT SST2 models
  typically score ~90%+ on similar data, so this is a safe bar)
- API: /analyze responds in well under 1s per request (no reason for it not to,
  given Task 28's direct-pipeline benchmark was ~74ms)
- UI: a user can paste text and get a result with zero instructions needed
