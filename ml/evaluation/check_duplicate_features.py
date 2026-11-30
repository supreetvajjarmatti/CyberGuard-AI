
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "data" / "processed"

files = sorted(DATA_DIR.glob("*_cleaned.csv"))

for file in files:

    print("\n" + "=" * 70)
    print("FILE:", file.name)
    print("=" * 70)

    df = pd.read_csv(file, low_memory=False)

    feature_df = df.drop(columns=["Label"])

    # Check identical columns
    duplicate_columns = []

    columns = feature_df.columns.tolist()

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            if feature_df[columns[i]].equals(
                feature_df[columns[j]]
            ):
                duplicate_columns.append(
                    (columns[i], columns[j])
                )

    print("\nDuplicate columns:")

    if duplicate_columns:
        for col1, col2 in duplicate_columns:
            print(f"{col1} == {col2}")
    else:
        print("No identical columns found.")

    # Check constant columns
    constant_columns = [
        col for col in columns
        if feature_df[col].nunique(dropna=False) <= 1
    ]

    print("\nConstant columns:")
    print(constant_columns)


print("\nFeature inspection completed.")
