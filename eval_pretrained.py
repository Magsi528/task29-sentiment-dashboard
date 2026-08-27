"""
Task 29 Part B - pretrained model eval + comparison + error analysis
RUN THIS ON YOUR OWN MACHINE (not the sandbox) - needs Hugging Face Hub access
to download the model weights, same as Task 28 Part A.

pip install transformers torch --break-system-packages   (if not already installed)

Needs test_with_baseline_preds.csv in the same folder (from baseline_model.py).
"""
import time
import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

df = pd.read_csv("test_with_baseline_preds.csv")

print("loading distilbert-base-uncased-finetuned-sst-2-english ...")
clf = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True,
    max_length=512,
)

t0 = time.time()
results = clf(df["review"].tolist(), batch_size=16)
elapsed = time.time() - t0
print(f"scored {len(df)} reviews in {elapsed:.1f}s ({elapsed/len(df)*1000:.1f}ms/review avg)")

df["distilbert_label"] = [1 if r["label"] == "POSITIVE" else 0 for r in results]
df["distilbert_score"] = [r["score"] for r in results]

acc = accuracy_score(df["label"], df["distilbert_label"])
p, r_, f1, _ = precision_recall_fscore_support(df["label"], df["distilbert_label"], average="binary")

print(f"\nDistilBERT TEST results:")
print(f"accuracy:  {acc:.4f}")
print(f"precision: {p:.4f}")
print(f"recall:    {r_:.4f}")
print(f"f1:        {f1:.4f}")
print("\n" + classification_report(df["label"], df["distilbert_label"], target_names=["negative", "positive"]))

baseline_acc = accuracy_score(df["label"], df["baseline_pred"])
print(f"\n=== BEFORE/AFTER COMPARISON ===")
print(f"baseline (TF-IDF + LogReg): {baseline_acc:.4f}")
print(f"DistilBERT (pretrained):    {acc:.4f}")
print(f"improvement: {(acc - baseline_acc) * 100:+.2f} points")

# error analysis: cases where DistilBERT is wrong
df["distilbert_correct"] = df["distilbert_label"] == df["label"]
errors = df[~df["distilbert_correct"]].sort_values("distilbert_score", ascending=False)
print(f"\n=== ERROR ANALYSIS: {len(errors)} DistilBERT misclassifications ===")
print("Top 5 most CONFIDENT wrong predictions (highest error-analysis value):")
for i, row in errors.head(5).iterrows():
    true_lbl = "positive" if row["label"] == 1 else "negative"
    pred_lbl = "positive" if row["distilbert_label"] == 1 else "negative"
    print(f"\n--- true={true_lbl}, predicted={pred_lbl} (conf={row['distilbert_score']:.3f}) ---")
    print(row["review"][:300])

# cases where baseline and DistilBERT disagree
disagree = df[df["baseline_pred"] != df["distilbert_label"]]
print(f"\n\nbaseline vs DistilBERT disagree on {len(disagree)}/{len(df)} reviews")
print(f"of those, DistilBERT was right {(disagree['distilbert_correct']).sum()} times, "
      f"baseline was right {(disagree['baseline_pred'] == disagree['label']).sum()} times")

df.to_csv("test_final_comparison.csv", index=False)
print("\nsaved: test_final_comparison.csv")
