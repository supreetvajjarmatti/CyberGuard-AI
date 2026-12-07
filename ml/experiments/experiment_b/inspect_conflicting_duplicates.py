
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

DATA_FILE = (
    ROOT / "ml" / "experiments" / "experiment_b"
    / "data" / "train.csv.gz"
)

df = pd.read_csv(DATA_FILE, low_memory=False)

feature_columns = [
    c for c in df.columns
    if c not in ["Label", "Target"]
]

X = df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
).replace([np.inf, -np.inf], np.nan)

hashes = pd.util.hash_pandas_object(
    X,
    index=False
)

df["_hash"] = hashes

conflicts = (
    df.groupby("_hash")
    .agg(
        record_count=("Label", "size"),
        category_count=("Label", "nunique"),
        categories=("Label", lambda x: list(x.unique())),
        targets=("Target", lambda x: list(x.unique()))
    )
)

conflicts = conflicts[conflicts["category_count"] > 1]

print("\nCONFLICTING DUPLICATE RECORDS")
print("=" * 75)

print("Number of conflicting feature groups:", len(conflicts))

for hash_value, row in conflicts.iterrows():

    print("\nHash:", hash_value)
    print("Records:", row["record_count"])
    print("Categories:", row["categories"])
    print("Targets:", row["targets"])

print("\nInspection completed.")
