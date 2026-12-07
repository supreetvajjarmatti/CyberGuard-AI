
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"

INPUT_FILE = DATA_DIR / "experiment_b_dataset.csv.gz"

TRAIN_FILE = DATA_DIR / "train.csv.gz"
TEST_FILE = DATA_DIR / "test.csv.gz"
SPLIT_INFO_FILE = DATA_DIR / "split_summary.json"

RANDOM_SEED = 42
TEST_SIZE = 0.20


print("\nEXPERIMENT B: TRAIN-TEST SPLITTING")
print("=" * 75)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, low_memory=False)

required_columns = {"Label", "Target"}

if not required_columns.issubset(df.columns):
    raise ValueError("Label or Target column is missing.")

if df["Label"].isna().any() or df["Target"].isna().any():
    raise ValueError("Missing labels detected.")

if df["Label"].value_counts().min() < 2:
    raise ValueError("At least one category has fewer than 2 records.")

print("Total records:", f"{len(df):,}")
print("Features:", len(df.columns) - 2)
print("\nSplitting by original attack category...")

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=df["Label"]
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_df.to_csv(
    TRAIN_FILE,
    index=False,
    compression="gzip"
)

test_df.to_csv(
    TEST_FILE,
    index=False,
    compression="gzip"
)

train_counts = {
    str(k): int(v)
    for k, v in train_df["Label"].value_counts().items()
}

test_counts = {
    str(k): int(v)
    for k, v in test_df["Label"].value_counts().items()
}

summary = {
    "random_seed": RANDOM_SEED,
    "test_size": TEST_SIZE,
    "stratified_by": "Label",
    "training_records": len(train_df),
    "testing_records": len(test_df),
    "training_category_counts": train_counts,
    "testing_category_counts": test_counts
}

with open(SPLIT_INFO_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

print("\n" + "=" * 75)
print("SPLIT SUMMARY")
print("=" * 75)

print("\nTraining records:", f"{len(train_df):,}")
print("Testing records:", f"{len(test_df):,}")

print("\nTRAINING CATEGORY COUNTS")
for label, count in train_df["Label"].value_counts().items():
    print(f"{label:<35} {count:>10,}")

print("\nTESTING CATEGORY COUNTS")
for label, count in test_df["Label"].value_counts().items():
    print(f"{label:<35} {count:>10,}")

print("\nFiles saved:")
print(TRAIN_FILE)
print(TEST_FILE)
print(SPLIT_INFO_FILE)

print("\nExperiment B splitting completed successfully.")
