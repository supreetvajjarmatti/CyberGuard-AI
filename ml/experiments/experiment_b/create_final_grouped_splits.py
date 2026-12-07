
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
RESULT_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "results"

SOURCE_FILE = DATA_DIR / "experiment_b_dataset.csv.gz"

TRAIN_FILE = DATA_DIR / "train_final.csv.gz"
VALIDATION_FILE = DATA_DIR / "validation_final.csv.gz"
TEST_FILE = DATA_DIR / "test_final.csv.gz"

SUMMARY_FILE = RESULT_DIR / "final_grouped_split_summary.json"

RANDOM_STATE = 42


# ============================================================
# LOAD ORIGINAL EXPERIMENT B DATASET
# ============================================================

print("\nEXPERIMENT B: FINAL GROUP-AWARE DATASET PREPARATION")
print("=" * 85)

if not SOURCE_FILE.exists():
    raise FileNotFoundError(SOURCE_FILE)

df = pd.read_csv(SOURCE_FILE, low_memory=False)

if "Label" not in df.columns or "Target" not in df.columns:
    raise ValueError("Label or Target column missing.")

feature_columns = [
    c for c in df.columns
    if c not in ["Label", "Target"]
]

if len(feature_columns) != 78:
    raise ValueError(
        f"Expected 78 features, found {len(feature_columns)}"
    )

df["Label"] = df["Label"].astype(str).str.strip()
df["Target"] = pd.to_numeric(
    df["Target"], errors="raise"
).astype(int)

if not set(df["Target"].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

X = df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
).replace([np.inf, -np.inf], np.nan)

print("Original records:", len(df))
print("Features:", len(feature_columns))
print("Attack categories:", df["Label"].nunique())


# ============================================================
# CREATE EXACT FEATURE GROUPS
# ============================================================

print("\nCreating feature groups...")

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

conflict_mask = df["_group"].isin(conflicting_groups)

removed_records = int(conflict_mask.sum())

df = df.loc[~conflict_mask].copy().reset_index(drop=True)

print("\nCONFLICT CLEANING")
print("-" * 85)
print("Conflicting groups:", len(conflicting_groups))
print("Records removed:", removed_records)
print("Remaining records:", len(df))


# ============================================================
# VERIFY EVERY CLASS HAS ENOUGH GROUPS
# ============================================================

class_group_counts = (
    df.groupby("Label")["_group"].nunique().sort_values()
)

print("\nUNIQUE GROUPS PER ATTACK CATEGORY")
print(class_group_counts.to_string())

if (class_group_counts < 5).any():
    raise ValueError(
        "At least one attack category has fewer than 5 unique "
        "feature groups. Review rare categories before splitting."
    )


# ============================================================
# OUTER SPLIT: 80% DEVELOPMENT / 20% TEST
# ============================================================

print("\nCreating outer 80:20 split...")

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

labels = df["Label"]
groups = df["_group"]

development_idx, test_idx = next(
    outer_splitter.split(
        df[feature_columns],
        labels,
        groups
    )
)


# ============================================================
# INNER SPLIT: 80% TRAIN / 20% VALIDATION
# ============================================================

print("Creating inner training-validation split...")

development_df = df.iloc[development_idx].copy()

inner_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE + 1
)

inner_train_local, validation_local = next(
    inner_splitter.split(
        development_df[feature_columns],
        development_df["Label"],
        development_df["_group"]
    )
)

train_idx = development_idx[inner_train_local]
validation_idx = development_idx[validation_local]


# ============================================================
# CREATE FINAL DATASETS
# ============================================================

train_df = df.iloc[train_idx].copy()
validation_df = df.iloc[validation_idx].copy()
test_df = df.iloc[test_idx].copy()


# ============================================================
# VERIFY GROUP SEPARATION
# ============================================================

train_groups = set(train_df["_group"])
validation_groups = set(validation_df["_group"])
test_groups = set(test_df["_group"])

train_validation = train_groups & validation_groups
train_test = train_groups & test_groups
validation_test = validation_groups & test_groups

print("\nFINAL GROUP OVERLAP VERIFICATION")
print("-" * 85)
print("Training vs Validation:", len(train_validation))
print("Training vs Test:", len(train_test))
print("Validation vs Test:", len(validation_test))

if train_validation or train_test or validation_test:
    raise RuntimeError("Group overlap detected. Splitting failed.")


# ============================================================
# SAVE DATASETS
# ============================================================

output_columns = feature_columns + ["Label", "Target"]

train_df[output_columns].to_csv(
    TRAIN_FILE,
    index=False,
    compression="gzip"
)

validation_df[output_columns].to_csv(
    VALIDATION_FILE,
    index=False,
    compression="gzip"
)

test_df[output_columns].to_csv(
    TEST_FILE,
    index=False,
    compression="gzip"
)


# ============================================================
# SUMMARY
# ============================================================

def distribution(frame):
    return {
        str(k): int(v)
        for k, v in frame["Label"].value_counts().items()
    }


summary = {
    "experiment": "Experiment B - Final group-aware split",
    "original_records": int(len(df) + removed_records),
    "conflicting_groups_removed": int(len(conflicting_groups)),
    "conflicting_records_removed": removed_records,
    "remaining_records": int(len(df)),
    "feature_count": len(feature_columns),
    "training_records": len(train_df),
    "validation_records": len(validation_df),
    "test_records": len(test_df),
    "training_categories": distribution(train_df),
    "validation_categories": distribution(validation_df),
    "test_categories": distribution(test_df),
    "training_validation_shared_groups": len(train_validation),
    "training_test_shared_groups": len(train_test),
    "validation_test_shared_groups": len(validation_test),
    "test_used_for_training": False
}

RESULT_DIR.mkdir(parents=True, exist_ok=True)

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nFINAL DATASET SIZES")
print("=" * 85)
print("Training:", f"{len(train_df):,}")
print("Validation:", f"{len(validation_df):,}")
print("Test:", f"{len(test_df):,}")

print("\nTRAINING CATEGORIES")
print(train_df["Label"].value_counts().to_string())

print("\nVALIDATION CATEGORIES")
print(validation_df["Label"].value_counts().to_string())

print("\nTEST CATEGORIES")
print(test_df["Label"].value_counts().to_string())

print("\nSaved files:")
print(TRAIN_FILE)
print(VALIDATION_FILE)
print(TEST_FILE)
print(SUMMARY_FILE)

print("\nALL THREE GROUP-AWARE SPLITS CREATED SUCCESSFULLY.")
