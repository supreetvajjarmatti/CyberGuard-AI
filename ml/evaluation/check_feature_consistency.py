
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "data" / "processed"
MODEL_DIR = ROOT / "ml" / "models"

FEATURE_PATH = MODEL_DIR / "xgboost_tuned_feature_names.joblib"

feature_names = joblib.load(FEATURE_PATH)
expected = set(feature_names)

print("Expected model features:", len(feature_names))

for file in sorted(DATA_DIR.glob("*_features.csv")):

    print("\n" + "=" * 65)
    print("FILE:", file.name)
    print("=" * 65)

    df = pd.read_csv(file, low_memory=False)

    actual = set(
        df.drop(columns=["Target"], errors="ignore")
          .select_dtypes(include=["number"])
          .columns
    )

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)

    print("Total rows:", len(df))
    print("Numeric features:", len(actual))
    print("Missing model features:", missing)
    print("Extra features:", extra)

    X = df.reindex(columns=feature_names)

    all_missing = X.columns[X.isna().all()].tolist()

    infinite_counts = (
        X.isin([float("inf"), float("-inf")]).sum()
    )

    infinite_features = (
        infinite_counts[infinite_counts > 0].to_dict()
    )

    print("Entirely missing features:", all_missing)
    print("Features containing infinity:", infinite_features)

    print("Total missing values:", int(X.isna().sum().sum()))

print("\nFeature consistency check completed.")
