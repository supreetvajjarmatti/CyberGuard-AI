
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "data" / "processed"
MODEL_DIR = ROOT / "ml" / "models"

MODEL_PATH = MODEL_DIR / "xgboost_tuned_filewise_pipeline.joblib"
FEATURE_PATH = MODEL_DIR / "xgboost_tuned_feature_names.joblib"

TARGET = "Target"

print("Loading saved model...")

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)

files = sorted(DATA_DIR.glob("Friday*_features.csv"))

if not files:
    raise FileNotFoundError("No Friday feature files found.")

for file in files:

    print("\n" + "=" * 65)
    print("FILE:", file.name)
    print("=" * 65)

    df = pd.read_csv(file, low_memory=False)

    y_test = df[TARGET].astype(int)

    X_test = df.drop(columns=[TARGET])
    X_test = X_test.select_dtypes(include=["number"])
    X_test = X_test.reindex(columns=feature_names)

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("Total records:", len(df))
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1-score:", round(f1, 4))

    print("\nConfusion Matrix:")
    print(pd.DataFrame(
        matrix,
        index=["Actual BENIGN", "Actual ATTACK"],
        columns=["Predicted BENIGN", "Predicted ATTACK"]
    ))

print("\nPer-file Friday evaluation completed.")
