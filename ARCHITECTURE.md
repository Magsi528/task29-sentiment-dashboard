# Architecture

## Local (two-tier) architecture

```mermaid
flowchart LR
    subgraph User
        A[Browser]
    end

    subgraph Frontend[Streamlit Frontend :8501]
        B[app.py]
    end

    subgraph Backend[FastAPI Backend :8000]
        C[main.py]
        D["model.py<br/>DistilBERT SST-2 pipeline"]
    end

    A -- "types text / uploads CSV" --> B
    B -- "HTTP POST /analyze or /analyze-batch" --> C
    C --> D
    D -- "label + confidence" --> C
    C -- "JSON response" --> B
    B -- "renders result + charts" --> A
```

## Deployed (single-process) architecture — Hugging Face Spaces

```mermaid
flowchart LR
    subgraph User
        A2[Browser]
    end

    subgraph Space[HF Space - single process]
        B2["app.py (Streamlit)"]
        D2["model.py<br/>DistilBERT SST-2 pipeline"]
    end

    A2 -- "types text / uploads CSV" --> B2
    B2 -- "direct function call<br/>(no HTTP hop)" --> D2
    D2 -- "label + confidence" --> B2
    B2 -- "renders result + charts" --> A2
```

The deployed version skips the HTTP hop between frontend and backend since both
run in the same process on the Space — see the README's "Deployment notes" for
why this trade-off was made instead of running two servers on a free Space.

## Data flow for evaluation (Part B, not part of the live app)

```mermaid
flowchart LR
    E[IMDB 50k CSV] --> F[prep_data.py]
    F --> G[train.csv / val.csv / test.csv]
    G --> H[baseline_model.py<br/>TF-IDF + LogReg]
    G --> I[eval_pretrained.py<br/>DistilBERT]
    H --> J[test_with_baseline_preds.csv]
    J --> I
    I --> K[test_final_comparison.csv<br/>+ metrics + error analysis]
```
