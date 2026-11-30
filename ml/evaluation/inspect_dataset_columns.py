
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

    print("Rows:", len(df))
    print("Total columns:", len(df.columns))

    print("\nOriginal attack labels:")

    print(
        df["Label"]
        .astype(str)
        .str.strip()
        .value_counts()
    )

    print("\nNon-numeric columns:")

    non_numeric = df.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    print(non_numeric)

    print("\nAll column names:")
    print(df.columns.tolist())
