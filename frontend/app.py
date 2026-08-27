"""
Task 29 Part C/D - frontend dashboard
Run with: streamlit run app.py
Expects the backend running at API_URL (default localhost:8000, override via
the API_URL env var for the deployed version).
"""
import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Sentiment Analysis Dashboard", page_icon="📊", layout="centered")
st.title("📊 Sentiment Analysis Dashboard")
st.caption("Paste text or upload a CSV to get instant sentiment predictions.")

# quick backend health check so errors are obvious instead of a stack trace later
try:
    health = requests.get(f"{API_URL}/healthz", timeout=5)
    backend_ok = health.status_code == 200
except requests.exceptions.RequestException:
    backend_ok = False

if not backend_ok:
    st.error(f"Can't reach the backend API at {API_URL}. Make sure it's running.")
    st.stop()

tab1, tab2 = st.tabs(["Single text", "Batch (CSV or multiple lines)"])

with tab1:
    text = st.text_area("Enter text to analyze", height=120, placeholder="e.g. This product completely exceeded my expectations!")
    if st.button("Analyze", type="primary", key="single"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing..."):
                try:
                    resp = requests.post(f"{API_URL}/analyze", json={"text": text}, timeout=30)
                    resp.raise_for_status()
                    data = resp.json()
                except requests.exceptions.RequestException as e:
                    st.error(f"Request failed: {e}")
                else:
                    label = data["label"]
                    conf = data["confidence"]
                    if label == "positive":
                        st.success(f"**Positive** ({conf:.1%} confidence)")
                    else:
                        st.error(f"**Negative** ({conf:.1%} confidence)")
                    st.caption(f"Response time: {data['latency_ms']} ms")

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
                try:
                    resp = requests.post(f"{API_URL}/analyze-batch", json={"texts": texts}, timeout=60)
                    resp.raise_for_status()
                    data = resp.json()
                except requests.exceptions.RequestException as e:
                    st.error(f"Request failed: {e}")
                else:
                    results_df = pd.DataFrame(data["results"])

                    col1, col2 = st.columns(2)
                    col1.metric("Positive", data["positive_count"])
                    col2.metric("Negative", data["negative_count"])

                    st.bar_chart(results_df["label"].value_counts())
                    st.write("Confidence distribution:")
                    st.bar_chart(results_df["confidence"])

                    st.dataframe(results_df, use_container_width=True)
                    st.caption(f"Batch response time: {data['latency_ms']} ms for {len(texts)} texts")
