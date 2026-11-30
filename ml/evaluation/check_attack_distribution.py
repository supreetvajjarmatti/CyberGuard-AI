
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ml" / "data" / "processed"

for file in sorted(DATA_DIR.glob("*_features.csv")):

    df = pd.read_csv(file, low_memory=False)

    print("\n" + "=" * 60)
    print("FILE:", file.name)
    print("=" * 60)

    print("Total records:", len(df))

    print("\nTarget distribution:")
    print(df["Target"].value_counts(dropna=False))

    # Display original attack labels if they are available
    label_columns = [
        col for col in df.columns
        if col.lower() in ["label", "attack_type", "attack"]
    ]

    for col in label_columns:
        print(f"\nDistribution of {col}:")
        print(df[col].value_counts(dropna=False))

    print("\nMissing target values:", df["Target"].isna().sum())
