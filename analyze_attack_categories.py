
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "ml" / "data" / "processed"

files = sorted(DATA_DIR.glob("*_cleaned.csv"))

print("\nCYBERGUARD-AI: ATTACK CATEGORY ANALYSIS")
print("=" * 85)

overall_counts = {}

for file in files:
    print(f"\nFILE: {file.name}")
    print("-" * 85)

    # Read only the Label column in chunks to reduce memory usage
    columns = pd.read_csv(file, nrows=0).columns.tolist()

    label_column = next(
        (c for c in columns if c.strip().lower() == "label"),
        None
    )

    if label_column is None:
        print("ERROR: Label column not found!")
        continue

    counts = {}

    for chunk in pd.read_csv(
        file,
        usecols=[label_column],
        chunksize=200_000,
        low_memory=False
    ):
        labels = (
            chunk[label_column]
            .fillna("MISSING")
            .astype(str)
            .str.strip()
        )

        chunk_counts = labels.value_counts()

        for label, count in chunk_counts.items():
            counts[label] = counts.get(label, 0) + int(count)
            overall_counts[label] = (
                overall_counts.get(label, 0) + int(count)
            )

    for label, count in sorted(
        counts.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{label:<35} {count:>12,}")

print("\n" + "=" * 85)
print("OVERALL ATTACK CATEGORY DISTRIBUTION")
print("=" * 85)

for label, count in sorted(
    overall_counts.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{label:<35} {count:>12,}")

print("\nAttack category analysis completed.")
