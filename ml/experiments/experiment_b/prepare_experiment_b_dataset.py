
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "data" / "processed"
EXPERIMENT_DIR = ROOT / "ml" / "experiments" / "experiment_b"
OUTPUT_DIR = EXPERIMENT_DIR / "data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "experiment_b_dataset.csv.gz"
MANIFEST_FILE = OUTPUT_DIR / "dataset_manifest.json"

CHUNK_SIZE = 100_000

BENIGN_CAP = 120_000
ATTACK_CAP = 30_000

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# FIND AND VALIDATE FILES
# ============================================================

files = sorted(DATA_DIR.glob("*_cleaned.csv"))

if not files:
    raise FileNotFoundError(
        f"No cleaned CSV files found in {DATA_DIR}"
    )

first_columns = pd.read_csv(
    files[0],
    nrows=0,
    encoding="utf-8-sig"
).columns.tolist()

label_column = next(
    (c for c in first_columns if c.strip().lower() == "label"),
    None
)

if label_column is None:
    raise ValueError("Label column not found.")

feature_columns = [
    c for c in first_columns if c != label_column
]

if len(feature_columns) != 78:
    raise ValueError(
        f"Expected 78 features, found {len(feature_columns)}"
    )


# ============================================================
# STRATIFIED RESERVOIR SAMPLING
# ============================================================

reservoirs = {}
full_counts = {}

print("\nCYBERGUARD-AI: EXPERIMENT B DATASET PREPARATION")
print("=" * 85)

for file in files:

    print(f"\nReading: {file.name}")

    columns = pd.read_csv(
        file,
        nrows=0,
        encoding="utf-8-sig"
    ).columns.tolist()

    if set(columns) != set(first_columns):
        raise ValueError(
            f"Column mismatch detected in {file.name}"
        )

    for chunk in pd.read_csv(
        file,
        usecols=first_columns,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False
    ):

        chunk[label_column] = (
            chunk[label_column]
            .fillna("MISSING")
            .astype(str)
            .str.strip()
        )

        # Convert all network features to numeric values.
        chunk[feature_columns] = chunk[feature_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        chunk[feature_columns] = chunk[feature_columns].replace(
            [np.inf, -np.inf],
            np.nan
        )

        for label, group in chunk.groupby(label_column):

            label = str(label).strip()

            if label == "MISSING":
                continue

            full_counts[label] = (
                full_counts.get(label, 0) + len(group)
            )

            cap = (
                BENIGN_CAP
                if label.upper() == "BENIGN"
                else ATTACK_CAP
            )

            group = group.copy()
            group["_sample_key"] = rng.random(len(group))

            if label in reservoirs:
                combined = pd.concat(
                    [reservoirs[label], group],
                    ignore_index=True
                )
            else:
                combined = group

            if len(combined) > cap:
                combined = combined.nlargest(
                    cap,
                    "_sample_key"
                )

            reservoirs[label] = combined

    print("Completed:", file.name)


# ============================================================
# COMBINE SAMPLES
# ============================================================

samples = []

for label, frame in reservoirs.items():

    frame = frame.drop(columns=["_sample_key"]).copy()

    frame["Label"] = label
    frame["Target"] = (
        frame["Label"].str.upper() != "BENIGN"
    ).astype(int)

    samples.append(frame)

dataset = pd.concat(samples, ignore_index=True)

# Shuffle the complete sampled dataset.
dataset = dataset.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

# Keep a consistent column order.
dataset = dataset[
    feature_columns + ["Label", "Target"]
]


# ============================================================
# SAVE DATASET AND MANIFEST
# ============================================================

dataset.to_csv(
    OUTPUT_FILE,
    index=False,
    compression="gzip"
)

sampled_counts = {
    str(label): int(count)
    for label, count in dataset["Label"].value_counts().items()
}

manifest = {
    "experiment": "Experiment B",
    "random_seed": RANDOM_SEED,
    "source_files": [file.name for file in files],
    "feature_count": len(feature_columns),
    "feature_columns": feature_columns,
    "label_column": "Label",
    "target_definition": {
        "BENIGN": 0,
        "ATTACK": 1
    },
    "sampling_limits": {
        "BENIGN": BENIGN_CAP,
        "each_attack_category": ATTACK_CAP
    },
    "original_category_counts": full_counts,
    "sampled_category_counts": sampled_counts,
    "total_sampled_records": len(dataset)
}

with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=4, ensure_ascii=False)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("EXPERIMENT B DATASET SUMMARY")
print("=" * 85)

print("\nSampled category counts:")

for label, count in dataset["Label"].value_counts().items():
    print(f"{label:<35} {count:>12,}")

print("\nTotal records:", f"{len(dataset):,}")
print("Feature count:", len(feature_columns))
print("BENIGN records:", int((dataset["Target"] == 0).sum()))
print("ATTACK records:", int((dataset["Target"] == 1).sum()))

print("\nDataset saved:")
print(OUTPUT_FILE)

print("\nManifest saved:")
print(MANIFEST_FILE)

print("\nExperiment B dataset preparation completed.")
