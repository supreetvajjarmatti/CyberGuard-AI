
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

EXP_DIR = ROOT / "ml" / "experiments" / "experiment_b"
DATA_DIR = ROOT / "ml" / "data" / "processed"
SPLIT_DIR = EXP_DIR / "data"
RESULT_DIR = EXP_DIR / "results_final"

SAMPLE_FILE = SPLIT_DIR / "experiment_b_dataset.csv.gz"
MANIFEST_FILE = SPLIT_DIR / "dataset_manifest.json"

SPLITS = {
    "Training": SPLIT_DIR / "train_final.csv.gz",
    "Validation": SPLIT_DIR / "validation_final.csv.gz",
    "Test": SPLIT_DIR / "test_final.csv.gz",
}

CHUNK_SIZE = 100_000


def normalize_features(df, features):
    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.astype("float64")


def make_keys(df, features):
    X = normalize_features(df, features)
    hashes = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy()

    labels = df["Label"].astype(str).str.strip().to_numpy()

    return list(zip(hashes.tolist(), labels.tolist()))


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_FILE, encoding="utf-8") as f:
        manifest = json.load(f)

    source_files = manifest["source_files"]
    features = manifest["feature_columns"]

    print("=" * 80)
    print("EXPERIMENT B: SOURCE CAPTURE PROVENANCE AUDIT")
    print("=" * 80)

    sample = pd.read_csv(SAMPLE_FILE, low_memory=False)

    wanted_keys = set(make_keys(sample, features))
    print("\nUnique sampled feature-label keys:", len(wanted_keys))

    # Map each sampled feature-label key to its original source files.
    source_map = {}

    for filename in source_files:
        path = DATA_DIR / filename
        print("\nScanning source:", filename)

        for chunk in pd.read_csv(
            path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):
            chunk["Label"] = (
                chunk["Label"].fillna("MISSING").astype(str).str.strip()
            )

            keys = make_keys(chunk, features)

            for key in set(keys):
                if key in wanted_keys:
                    source_map.setdefault(key, set()).add(filename)

    print("\nSource matching completed.")

    results = {
        "source_files": source_files,
        "splits": {},
    }

    for split_name, split_path in SPLITS.items():
        print("\n" + "-" * 75)
        print("SPLIT:", split_name)

        if not split_path.exists():
            print("Missing:", split_path)
            continue

        matched = 0
        unmatched = 0
        ambiguous = 0
        source_counts = {name: 0 for name in source_files}

        for chunk in pd.read_csv(
            split_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):
            keys = make_keys(chunk, features)

            for key in keys:
                candidates = source_map.get(key, set())

                if not candidates:
                    unmatched += 1
                    continue

                matched += 1

                if len(candidates) > 1:
                    ambiguous += 1

                for filename in candidates:
                    source_counts[filename] += 1

        total = matched + unmatched

        split_result = {
            "total_records": total,
            "matched_records": matched,
            "unmatched_records": unmatched,
            "ambiguous_records": ambiguous,
            "source_candidate_counts": source_counts,
        }

        results["splits"][split_name] = split_result

        print("Total records:", total)
        print("Matched records:", matched)
        print("Unmatched records:", unmatched)
        print("Ambiguous source matches:", ambiguous)

        print("\nSource-file candidate counts:")
        for filename, count in source_counts.items():
            print(f"{filename}: {count}")

    output = RESULT_DIR / "capture_provenance_audit.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 80)
    print("AUDIT COMPLETED")
    print("Saved:", output)
    print("=" * 80)


if __name__ == "__main__":
    main()
