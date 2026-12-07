
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX_cleaned.csv"
)

MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "xgboost_model.joblib"
FEATURE_PATH = PROJECT_ROOT / "ml" / "models" / "feature_names.joblib"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "friday_portscan_evaluation.txt"


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

print("\n========================================")
print(" CYBERGUARD-AI FRIDAY PORTSCAN EVALUATION")
print("========================================")

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not FEATURE_PATH.exists():
    raise FileNotFoundError(f"Feature names not found: {FEATURE_PATH}")

print("\nLoading Friday PortScan dataset...")

df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.str.strip()

print("Original dataset records:", len(df))

if "Label" not in df.columns:
    raise ValueError("The CSV must contain a 'Label' column.")

model = joblib.load(MODEL_PATH)
feature_names = list(joblib.load(FEATURE_PATH))

print("Model loaded successfully.")
print("Expected features:", len(feature_names))


# ==========================================
# 3. VALIDATE FEATURES
# ==========================================

missing = set(feature_names) - set(df.columns)
unexpected = set(df.columns) - set(feature_names) - {"Label", "Target"}

if missing:
    raise ValueError(
        "Missing model features in CSV: " + ", ".join(sorted(missing))
    )

if unexpected:
    print("\nAdditional CSV columns (not used):")
    print(sorted(unexpected))

if len(feature_names) != 78:
    raise ValueError(
        f"Expected 78 model features, found {len(feature_names)}"
    )

print("\nAll required model features are present.")


# ==========================================
# 4. PREPARE ACTUAL LABELS
# ==========================================

labels = df["Label"].astype("string").str.strip().str.upper()

# BENIGN = 0
# Every non-BENIGN attack label = 1

known_labels = labels.notna() & (labels != "")

y_true = (labels != "BENIGN").astype(int)


# ==========================================
# 5. PREPARE NUMERIC FEATURES
# ==========================================

X = df[feature_names].copy()

for column in feature_names:
    X[column] = pd.to_numeric(X[column], errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

valid_rows = known_labels & X.notna().all(axis=1)

X = X.loc[valid_rows].copy()
y_true = y_true.loc[valid_rows].astype(int)

print("\n========================================")
print(" DATASET VALIDATION")
print("========================================")

print("Original records:", len(df))
print("Valid records:", len(X))
print("Skipped records:", len(df) - len(X))

print("\nActual label distribution:")
print(y_true.value_counts().rename(index={
    0: "BENIGN",
    1: "ATTACK"
}))


# ==========================================
# 6. PREDICT USING EXISTING XGBOOST MODEL
# ==========================================

print("\nRunning XGBoost predictions...")

y_pred = model.predict(X)
y_pred = np.asarray(y_pred).astype(int)

if not set(np.unique(y_pred)).issubset({0, 1}):
    raise ValueError("Model returned unexpected prediction labels.")

# ==========================================
# 7. CALCULATE EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

roc_auc = None

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X)

    if len(model.classes_) == 2 and len(np.unique(y_true)) == 2:
        attack_index = list(model.classes_).index(1)

        roc_auc = roc_auc_score(
            y_true,
            probabilities[:, attack_index]
        )


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

benign_predictions = int(np.sum(y_pred == 0))
attack_predictions = int(np.sum(y_pred == 1))

results = []

results.append("CYBERGUARD-AI: FRIDAY PORTSCAN EVALUATION")
results.append("=" * 50)
results.append(f"Dataset: {CSV_PATH.name}")
results.append(f"Total original records: {len(df)}")
results.append(f"Valid records evaluated: {len(X)}")
results.append(f"Skipped records: {len(df) - len(X)}")
results.append("")
results.append("PREDICTION DISTRIBUTION")
results.append(f"BENIGN predictions: {benign_predictions}")
results.append(f"ATTACK predictions: {attack_predictions}")
results.append("")
results.append("EVALUATION METRICS")
results.append(f"Accuracy:  {accuracy * 100:.2f}%")
results.append(f"Precision: {precision * 100:.2f}%")
results.append(f"Recall:    {recall * 100:.2f}%")
results.append(f"F1-score:  {f1 * 100:.2f}%")

if roc_auc is not None:
    results.append(f"ROC-AUC:   {roc_auc:.4f}")
else:
    results.append("ROC-AUC: Not available")

results.append("")
results.append("CONFUSION MATRIX")
results.append("Rows = Actual, Columns = Predicted")
results.append("                 Predicted BENIGN  Predicted ATTACK")
results.append(
    f"Actual BENIGN       {cm[0, 0]:12d}  {cm[0, 1]:16d}"
)
results.append(
    f"Actual ATTACK       {cm[1, 0]:12d}  {cm[1, 1]:16d}"
)

results.append("")
results.append("CLASSIFICATION REPORT")
results.append(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)

report_text = "\n".join(results)

print("\n" + report_text)


# ==========================================
# 9. SAVE EVALUATION REPORT
# ==========================================

REPORT_PATH.write_text(
    report_text,
    encoding="utf-8"
)

print("\n========================================")
print("Evaluation completed successfully.")
print("Report saved to:")
print(REPORT_PATH)
print("========================================")
