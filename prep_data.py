"""
Task 29 Part B - data prep
Splits the IMDB 50k reviews into train/val/test, stratified, seed=42.
Small-ish sizes on purpose (fast to run, fast for the pretrained model to score
on a slow CPU) - this is an eval/comparison exercise, not a from-scratch training
job, so we don't need the full 50k.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("imdb_full.csv")
df["label"] = (df["sentiment"] == "positive").astype(int)  # 1=positive, 0=negative

# strip the <br /> HTML leftovers from the IMDB export
df["review"] = df["review"].str.replace("<br />", " ", regex=False)

# stratified sample down to a manageable size, then split
pos = df[df["label"] == 1].sample(n=5500, random_state=42)
neg = df[df["label"] == 0].sample(n=5500, random_state=42)
sample = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)

train_val, test = train_test_split(
    sample, test_size=2000, stratify=sample["label"], random_state=42
)
train, val = train_test_split(
    train_val, test_size=1000, stratify=train_val["label"], random_state=42
)

train.to_csv("train.csv", index=False)
val.to_csv("val.csv", index=False)
test.to_csv("test.csv", index=False)

print(f"train: {len(train)}  val: {len(val)}  test: {len(test)}")
print("label balance (train):")
print(train["label"].value_counts())
