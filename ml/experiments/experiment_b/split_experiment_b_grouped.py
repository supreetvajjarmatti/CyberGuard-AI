
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"

INPUT_FILE = DATA_DIR / "train.csv.gz"

OUTPUT_TRAIN = DATA_DIR / "train_grouped.csv.gz"
OUTPUT_VALIDATION = DATA_DIR / "validation_grouped.csv.gz"

SUMMARY_FILE = (
    ROOT / "ml" / "experiments" / "experiment_b"
    / "results" / "grouped_split_summary.json"
)

RANDOM_STATE = 42


# ============================================================
# LOAD DATASET
# ============================================================

print("\nEXPERIMENT B: GROUP-AWARE DATASET SPLIT")
print("=" * 75)

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original records:", len(df))

feature_columns = [
    column for column in df.columns
    if column not in ["Label", "Target"]
]

X = df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace([np.inf, -np.inf], np.nan)


# ============================================================
# CREATE FEATURE GROUPS
# ============================================================

print("\nCreating feature hashes...")

df["_group"] = pd.util.hash_pandas_object(
    X,
    index=False
).astype("uint64")


# ============================================================
# REMOVE CONFLICTING LABEL GROUPS
# ============================================================

group_stats = df.groupby("_group").agg(
    label_count=("Label", "nunique"),
    target_count=("Target", "nunique")
)

conflicting_groups = group_stats[
    (group_stats["label_count"] > 1)
    | (group_stats["target_count"] > 1)
].index

conflicting_mask = df["_group"].isin(conflicting_groups)

removed_records = int(conflicting_mask.sum())

df_clean = df.loc[~conflicting_mask].copy()

print("\nCONFLICTING GROUP CLEANING")
print("-" * 75)
print("Conflicting groups removed:", len(conflicting_groups))
print("Records removed:", removed_records)
print("Remaining records:", len(df_clean))


# ============================================================
# GROUP-AWARE STRATIFIED SPLIT
# ============================================================

print("\nCreating 80:20 group-aware split...")

X_groups = df_clean[feature_columns]
y = df_clean["Target"].astype(int)
groups = df_clean["_group"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, validation_idx = next(
    splitter.split(X_groups, y, groups)
)

train_df = df_clean.iloc[train_idx].copy()
validation_df = df_clean.iloc[validation_idx].copy()


# ============================================================
# VERIFY NO DUPLICATE GROUP OVERLAP
# ============================================================

train_groups = set(train_df["_group"])
validation_groups = set(validation_df["_group"])

overlap = train_groups.intersection(validation_groups)

print("\nGROUP OVERLAP VERIFICATION")
print("-" * 75)
print("Shared feature groups:", len(overlap))

if overlap:
    raise RuntimeError(
        "Duplicate groups found across training and validation!"
    )


# ============================================================
# SAVE DATASETS
# ============================================================

train_df = train_df.drop(columns=["_group"])
validation_df = validation_df.drop(columns=["_group"])

train_df.to_csv(
    OUTPUT_TRAIN,
    index=False,
    compression="gzip"
)

validation_df.to_csv(
    OUTPUT_VALIDATION,
    index=False,
    compression="gzip"
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = {
    "experiment": "Experiment B - Group-aware validation",
    "original_records": int(len(df)),
    "conflicting_groups_removed": int(len(conflicting_groups)),
    "conflicting_records_removed": removed_records,
    "remaining_records": int(len(df_clean)),
    "training_records": int(len(train_df)),
    "validation_records": int(len(validation_df)),
    "training_percentage": round(
        len(train_df) / len(df_clean) * 100, 2
    ),
    "validation_percentage": round(
        len(validation_df) / len(df_clean) * 100, 2
    ),
    "shared_feature_groups": len(overlap),
    "training_target_distribution": {
        str(k): int(v)
        for k, v in train_df["Target"].value_counts().items()
    },
    "validation_target_distribution": {
        str(k): int(v)
        for k, v in validation_df["Target"].value_counts().items()
    },
    "feature_count": len(feature_columns),
    "random_state": RANDOM_STATE
}

SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nFINAL DATASET SIZES")
print("=" * 75)
print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Features:", len(feature_columns))

print("\nTRAINING TARGET DISTRIBUTION")
print(train_df["Target"].value_counts().sort_index())

print("\nVALIDATION TARGET DISTRIBUTION")
print(validation_df["Target"].value_counts().sort_index())

print("\nSaved files:")
print(OUTPUT_TRAIN)
print(OUTPUT_VALIDATION)
print(SUMMARY_FILE)

print("\nGROUP-AWARE SPLIT COMPLETED SUCCESSFULLY.")
