
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "ml" / "data" / "processed"

files = sorted(DATA_DIR.glob("*_features.csv"))

print("\nCYBERGUARD-AI: DATASET AUDIT")
print("=" * 75)

reference_features = None

for file in files:
    print(f"\nFile: {file.name}")

    # Read only Target to reduce memory usage
    target = pd.read_csv(
        file,
        usecols=["Target"],
        low_memory=False
    )["Target"]

    print("Total records:", len(target))
    print("BENIGN:", int((target == 0).sum()))
    print("ATTACK:", int((target == 1).sum()))
    print("Invalid labels:", int((~target.isin([0, 1])).sum()))

    # Read column names without loading the dataset
    columns = pd.read_csv(file, nrows=0).columns.tolist()
    features = [c for c in columns if c != "Target"]

    print("Feature count:", len(features))

    if reference_features is None:
        reference_features = set(features)
    else:
        missing = reference_features - set(features)
        extra = set(features) - reference_features

        print("Missing features:", len(missing))
        print("Extra features:", len(extra))

        if missing or extra:
            print("WARNING: Feature columns do not match!")

print("\nAUDIT COMPLETED")
