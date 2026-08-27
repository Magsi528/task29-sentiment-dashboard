"""
Task 29 - HF Spaces deployment entrypoint.
Same dashboard as frontend/app.py, but calls the model directly instead of going
through the FastAPI backend over HTTP. This is a deliberate simplification for
the hosted demo: a free HF Space runs one process, so rather than fight with
supervisord/subprocess tricks to run two servers (uvicorn + streamlit) in one
Space - the exact kind of extra moving part that caused unresolved problems in
Task 28 - the deployed demo imports model.py directly.

The real two-tier architecture (separate FastAPI backend + Streamlit frontend
talking over HTTP) is what you run locally and what satisfies the "backend API"
requirement - see backend/main.py and frontend/app.py. This file is documented
in the README as the deployment-specific trade-off.
"""
import time
from model import analyze_text, analyze_batch

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sentiment Analysis Dashboard", page_icon="📊", layout="centered")
st.title("📊 Sentiment Analysis Dashboard")
st.caption("Paste text or upload a CSV to get instant sentiment predictions.")

tab1, tab2 = st.tabs(["Single text", "Batch (CSV or multiple lines)"])

with tab1:
    text = st.text_area("Enter text to analyze", height=120, placeholder="e.g. This product completely exceeded my expectations!")
    if st.button("Analyze", type="primary", key="single"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing..."):
                t0 = time.time()
                result = analyze_text(text)
                latency = (time.time() - t0) * 1000

            if result["label"] == "positive":
                st.success(f"**Positive** ({result['confidence']:.1%} confidence)")
            else:
                st.error(f"**Negative** ({result['confidence']:.1%} confidence)")
            st.caption(f"Response time: {latency:.1f} ms")

with tab2:
    st.write("Upload a CSV with a `text` column, or paste multiple lines below.")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    pasted = st.text_area("Or paste one text per line", height=120)

    if st.button("Analyze batch", type="primary", key="batch"):
        texts = []
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if "text" not in df_in.columns:
                st.error("CSV must have a column named 'text'.")
                st.stop()
            texts = df_in["text"].dropna().astype(str).tolist()
        elif pasted.strip():
            texts = [line.strip() for line in pasted.splitlines() if line.strip()]

        if not texts:
            st.warning("Provide a CSV or paste some lines first.")
        else:
            with st.spinner(f"Analyzing {len(texts)} texts..."):
                t0 = time.time()
                results = analyze_batch(texts)
                latency = (time.time() - t0) * 1000

            results_df = pd.DataFrame(results)
            pos_count = (results_df["label"] == "positive").sum()

            col1, col2 = st.columns(2)
            col1.metric("Positive", int(pos_count))
            col2.metric("Negative", int(len(results_df) - pos_count))

            st.bar_chart(results_df["label"].value_counts())
            st.write("Confidence distribution:")
            st.bar_chart(results_df["confidence"])

            st.dataframe(results_df, use_container_width=True)
            st.caption(f"Batch response time: {latency:.1f} ms for {len(texts)} texts")
