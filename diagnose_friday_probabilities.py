
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "ml" / "data" / "processed"
MODEL_DIR = ROOT / "ml" / "models"

MODEL_PATH = MODEL_DIR / "xgboost_tuned_filewise_pipeline.joblib"
FEATURE_PATH = MODEL_DIR / "xgboost_tuned_feature_names.joblib"

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)

files = sorted(DATA_DIR.glob("Friday*_features.csv"))

print("\nCYBERGUARD-AI: FRIDAY PROBABILITY DIAGNOSTICS")
print("=" * 75)

for file in files:
    print("\nFILE:", file.name)
    print("-" * 75)

    df = pd.read_csv(file, low_memory=False)

    y = df["Target"].astype(int)

    X = df.drop(columns=["Target"])
    X = X.select_dtypes(include=["number"])
    X = X.reindex(columns=feature_names)
    X = X.replace([np.inf, -np.inf], np.nan)

    probabilities = model.predict_proba(X)[:, 1]

    results = pd.DataFrame({
        "Actual": y.to_numpy(),
        "AttackProbability": probabilities
    })

    for label, name in [(0, "BENIGN"), (1, "ATTACK")]:
        scores = results.loc[
            results["Actual"] == label,
            "AttackProbability"
        ]

        print(f"\nActual {name}: {len(scores)} records")

        if len(scores) == 0:
            continue

        print("Mean probability:", round(scores.mean(), 5))
        print("Minimum:", round(scores.min(), 5))
        print("25%:", round(scores.quantile(0.25), 5))
        print("50%:", round(scores.quantile(0.50), 5))
        print("75%:", round(scores.quantile(0.75), 5))
        print("Maximum:", round(scores.max(), 5))

    print("\nActual ATTACK records above probability thresholds:")

    attack_scores = results.loc[
        results["Actual"] == 1,
        "AttackProbability"
    ]

    for threshold in [0.50, 0.30, 0.20, 0.10, 0.05, 0.01]:
        detected = int((attack_scores >= threshold).sum())
        recall = detected / len(attack_scores) * 100

        print(
            f"Threshold {threshold:.2f}: "
            f"{detected} detected | Recall {recall:.2f}%"
        )

print("\nProbability diagnostics completed.")
