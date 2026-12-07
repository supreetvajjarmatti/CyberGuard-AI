
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"

FILES = {
    "Training": DATA_DIR / "train_grouped.csv.gz",
    "Validation": DATA_DIR / "validation_grouped.csv.gz",
    "Test": DATA_DIR / "test.csv.gz"
}

print("\nEXPERIMENT B: FINAL TEST DUPLICATE AUDIT")
print("=" * 85)

datasets = {}
feature_columns = None

for split_name, file_path in FILES.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path, low_memory=False)

    if "Label" not in df.columns or "Target" not in df.columns:
        raise ValueError(f"Label or Target missing in {split_name}")

    current_features = [
        c for c in df.columns
        if c not in ["Label", "Target"]
    ]

    if feature_columns is None:
        feature_columns = current_features
    elif current_features != feature_columns:
        raise ValueError("Feature columns do not match.")

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace([float("inf"), float("-inf")], float("nan"))

    hashes = pd.util.hash_pandas_object(
        X,
        index=False
    )

    datasets[split_name] = pd.DataFrame({
        "_hash": hashes.to_numpy(),
        "Label": df["Label"].astype(str).str.strip().to_numpy(),
        "Target": df["Target"].astype(int).to_numpy(),
        "Split": split_name
    })

    print(f"{split_name} records: {len(df):,}")


# ============================================================
# CROSS-SPLIT DUPLICATE AUDIT
# ============================================================

print("\nCROSS-SPLIT EXACT DUPLICATE CHECK")
print("-" * 85)

for first, second in [
    ("Training", "Validation"),
    ("Training", "Test"),
    ("Validation", "Test")
]:

    first_hashes = set(datasets[first]["_hash"])
    second_hashes = set(datasets[second]["_hash"])

    shared = first_hashes.intersection(second_hashes)

    matching_rows = datasets[second]["_hash"].isin(
        first_hashes
    ).sum()

    print(f"\n{first} vs {second}")
    print("Shared unique feature hashes:", len(shared))
    print(
        f"{second} records matching {first}:",
        int(matching_rows)
    )


# ============================================================
# CHECK LABEL CONFLICTS ACROSS ALL THREE DATASETS
# ============================================================

combined = pd.concat(
    datasets.values(),
    ignore_index=True
)

grouped = combined.groupby("_hash").agg(
    record_count=("Target", "size"),
    target_count=("Target", "nunique"),
    label_count=("Label", "nunique"),
    labels=("Label", lambda x: sorted(set(x))),
    splits=("Split", lambda x: sorted(set(x)))
)

target_conflicts = grouped[
    grouped["target_count"] > 1
]

label_conflicts = grouped[
    grouped["label_count"] > 1
]

print("\nLABEL CONFLICT AUDIT")
print("-" * 85)
print("Conflicting binary-target groups:", len(target_conflicts))
print("Conflicting attack-category groups:", len(label_conflicts))

print("\nConflicting binary-target examples:")

for hash_value, row in target_conflicts.head(20).iterrows():

    print(
        "Hash:", hash_value,
        "| Records:", row["record_count"],
        "| Labels:", row["labels"],
        "| Splits:", row["splits"]
    )

print("\nAUDIT COMPLETED.")
print("No test predictions or test metrics were calculated.")
