
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"
TRAIN_FILE = DATA_DIR / "train.csv.gz"

print("\nEXPERIMENT B: VALIDATION DUPLICATE AUDIT")
print("=" * 75)

df = pd.read_csv(TRAIN_FILE, low_memory=False)

feature_columns = [
    c for c in df.columns
    if c not in ["Label", "Target"]
]

X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

labels = df["Label"].astype(str).str.strip()

# Recreate the exact training/validation split.
train_indices, val_indices = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42,
    stratify=labels
)

X_train = X.iloc[train_indices].reset_index(drop=True)
X_val = X.iloc[val_indices].reset_index(drop=True)

label_train = labels.iloc[train_indices].reset_index(drop=True)
label_val = labels.iloc[val_indices].reset_index(drop=True)

# Hash feature values only, not labels.
train_hashes = pd.util.hash_pandas_object(
    X_train,
    index=False
).to_numpy(dtype=np.uint64)

val_hashes = pd.util.hash_pandas_object(
    X_val,
    index=False
).to_numpy(dtype=np.uint64)

train_hash_set = set(train_hashes.tolist())
val_hash_set = set(val_hashes.tolist())

overlap = train_hash_set.intersection(val_hash_set)

# Count validation records whose feature hash also exists in training.
overlap_validation_rows = int(
    np.isin(val_hashes, list(train_hash_set)).sum()
)

# Check whether identical feature hashes have conflicting labels.
train_hash_labels = {}

for h, label in zip(train_hashes, label_train):
    train_hash_labels.setdefault(int(h), set()).add(label)

conflicting_hashes = 0

for h, label in zip(val_hashes, label_val):
    existing = train_hash_labels.get(int(h))

    if existing is not None and label not in existing:
        conflicting_hashes += 1

print("\nDATASET SIZES")
print("Training rows:", f"{len(X_train):,}")
print("Validation rows:", f"{len(X_val):,}")

print("\nUNIQUE FEATURE HASHES")
print("Training unique hashes:", f"{len(train_hash_set):,}")
print("Validation unique hashes:", f"{len(val_hash_set):,}")

print("\nCROSS-SPLIT DUPLICATE CHECK")
print("Unique hashes shared:", f"{len(overlap):,}")
print(
    "Validation rows matching training:",
    f"{overlap_validation_rows:,}"
)
print(
    "Percentage of validation rows matching training:",
    f"{100 * overlap_validation_rows / len(X_val):.4f}%"
)

print(
    "Matching records with conflicting labels:",
    f"{conflicting_hashes:,}"
)

print("\nAUDIT COMPLETED.")
