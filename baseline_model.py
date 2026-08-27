"""
Task 29 Part B - classical baseline
TF-IDF + Logistic Regression. This is the "before" in the before/after comparison
required by Part B - the pretrained DistilBERT model is the "after".
"""
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

train = pd.read_csv("train.csv")
val = pd.read_csv("val.csv")
test = pd.read_csv("test.csv")

vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
X_train = vec.fit_transform(train["review"])
X_val = vec.transform(val["review"])
X_test = vec.transform(test["review"])

clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
clf.fit(X_train, train["label"])

val_acc = accuracy_score(val["label"], clf.predict(X_val))
print(f"baseline val accuracy: {val_acc:.4f}")

test_preds = clf.predict(X_test)
test_acc = accuracy_score(test["label"], test_preds)
p, r, f1, _ = precision_recall_fscore_support(test["label"], test_preds, average="binary")

print(f"\nbaseline TEST results:")
print(f"accuracy:  {test_acc:.4f}")
print(f"precision: {p:.4f}")
print(f"recall:    {r:.4f}")
print(f"f1:        {f1:.4f}")
print("\n" + classification_report(test["label"], test_preds, target_names=["negative", "positive"]))

# save predictions for error analysis + model comparison later
test_out = test.copy()
test_out["baseline_pred"] = test_preds
test_out["baseline_proba_pos"] = clf.predict_proba(X_test)[:, 1]
test_out.to_csv("test_with_baseline_preds.csv", index=False)

joblib.dump(clf, "baseline_model.joblib")
joblib.dump(vec, "baseline_vectorizer.joblib")
print("\nsaved: baseline_model.joblib, baseline_vectorizer.joblib, test_with_baseline_preds.csv")
