
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "train_final.csv.gz"

df = pd.read_csv(DATA_FILE)

pairs = [
    ("Fwd PSH Flags", "SYN Flag Count"),
    ("Fwd URG Flags", "CWE Flag Count"),
    ("RST Flag Count", "ECE Flag Count"),
    ("Fwd Header Length", "Fwd Header Length.1"),
]

print("\nCYBERGUARD-AI: SUSPICIOUS FEATURE INVESTIGATION")
print("=" * 85)

for col1, col2 in pairs:

    print(f"\nPAIR: {col1}  <=>  {col2}")
    print("-" * 85)

    if col1 not in df.columns or col2 not in df.columns:
        print("One or both columns are missing.")
        continue

    s1 = pd.to_numeric(df[col1], errors="coerce")
    s2 = pd.to_numeric(df[col2], errors="coerce")

    equal = s1.eq(s2) | (s1.isna() & s2.isna())

    print("Identical rows:", int(equal.sum()))
    print("Different rows:", int((~equal).sum()))

    print(f"\n{col1}")
    print("Unique values:", int(s1.nunique()))
    print("Value counts:")
    print(s1.value_counts(dropna=False).head(15).to_string())

    print(f"\n{col2}")
    print("Unique values:", int(s2.nunique()))
    print("Value counts:")
    print(s2.value_counts(dropna=False).head(15).to_string())

    print("\nValues by target:")
    for col in [col1, col2]:
        print(f"\nFeature: {col}")
        print(
            df.groupby("Target")[col]
            .agg(["count", "nunique", "min", "max", "mean"])
            .to_string()
        )

print("\nINVESTIGATION COMPLETED")
print("=" * 85)
