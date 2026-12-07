
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"
MODEL_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "models_final"
RESULT_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "results_final"

TRAIN_FILE = DATA_DIR / "train_final.csv.gz"
VALIDATION_FILE = DATA_DIR / "validation_final.csv.gz"
TEST_FILE = DATA_DIR / "test_final.csv.gz"

MODEL_FILE = MODEL_DIR / "xgboost_baseline.joblib"

METRICS_FILE = RESULT_DIR / "experiment_b_final_test_metrics.json"
FAMILY_FILE = RESULT_DIR / "attack_family_final_test.csv"

EXPECTED_FEATURES = 78


# ============================================================
# LOAD SELECTED MODEL
# ============================================================

print("\nCYBERGUARD-AI: EXPERIMENT B FINAL TEST EVALUATION")
print("=" * 90)

for file_path in [
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE,
    MODEL_FILE
]:
    if not file_path.exists():
        raise FileNotFoundError(file_path)

print("Selected model: XGBoost Baseline")
print("Model file:", MODEL_FILE.name)

model = joblib.load(MODEL_FILE)


# ============================================================
# LOAD DATASETS
# ============================================================

train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
val_df = pd.read_csv(VALIDATION_FILE, low_memory=False)
test_df = pd.read_csv(TEST_FILE, low_memory=False)

required_columns = {"Label", "Target"}

for name, frame in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    if not required_columns.issubset(frame.columns):
        raise ValueError(
            f"{name} dataset is missing Label or Target."
        )

feature_columns = [
    c for c in train_df.columns
    if c not in ["Label", "Target"]
]

if len(feature_columns) != EXPECTED_FEATURES:
    raise ValueError(
        f"Expected {EXPECTED_FEATURES} features, "
        f"found {len(feature_columns)}."
    )

for name, frame in [
    ("Validation", val_df),
    ("Test", test_df)
]:
    current_features = [
        c for c in frame.columns
        if c not in ["Label", "Target"]
    ]

    if current_features != feature_columns:
        raise ValueError(
            f"{name} feature columns do not match training."
        )


# ============================================================
# VERIFY LABEL AND TARGET CONSISTENCY
# ============================================================

for name, frame in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    labels = frame["Label"].astype(str).str.strip()
    targets = pd.to_numeric(
        frame["Target"], errors="raise"
    ).astype(int)

    if not set(targets.unique()).issubset({0, 1}):
        raise ValueError(
            f"{name} contains invalid binary targets."
        )

    if not (
        (labels.str.upper() == "BENIGN")
        == (targets == 0)
    ).all():
        raise ValueError(
            f"{name} Label and Target values are inconsistent."
        )


# ============================================================
# FINAL EXACT-DUPLICATE SEPARATION CHECK
# ============================================================

print("\nFINAL EXACT FEATURE-GROUP SEPARATION CHECK")
print("-" * 80)

def feature_hashes(frame):

    features = frame[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    return set(
        pd.util.hash_pandas_object(
            features,
            index=False
        )
    )


train_hashes = feature_hashes(train_df)
validation_hashes = feature_hashes(val_df)
test_hashes = feature_hashes(test_df)

overlap_train_val = train_hashes & validation_hashes
overlap_train_test = train_hashes & test_hashes
overlap_val_test = validation_hashes & test_hashes

print("Training vs Validation:", len(overlap_train_val))
print("Training vs Test:", len(overlap_train_test))
print("Validation vs Test:", len(overlap_val_test))

if (
    overlap_train_val
    or overlap_train_test
    or overlap_val_test
):
    raise RuntimeError(
        "Exact feature-group overlap detected. "
        "Final test evaluation stopped."
    )

print("All exact feature-group separation checks passed.")


# ============================================================
# PREPARE RESERVED TEST DATA
# ============================================================

X_test = test_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
).replace([np.inf, -np.inf], np.nan)

y_test = pd.to_numeric(
    test_df["Target"],
    errors="raise"
).astype(int).reset_index(drop=True)

labels_test = (
    test_df["Label"]
    .astype(str)
    .str.strip()
    .reset_index(drop=True)
)

print("\nDATASET INFORMATION")
print("-" * 80)
print("Training records:", f"{len(train_df):,}")
print("Validation records:", f"{len(val_df):,}")
print("Final test records:", f"{len(test_df):,}")
print("Features:", len(feature_columns))
print("Test attack categories:", labels_test.nunique())

print("\nTest target distribution:")
print(y_test.value_counts().sort_index().to_string())


# ============================================================
# ONE-TIME FINAL TEST PREDICTION
# ============================================================

print("\nRunning final test prediction...")

predictions = model.predict(X_test).astype(int)

probabilities = model.predict_proba(X_test)[:, 1]


# ============================================================
# CALCULATE FINAL TEST METRICS
# ============================================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0 else 0.0
)

false_positive_rate = (
    fp / (fp + tn)
    if (fp + tn) > 0 else 0.0
)


# ============================================================
# PRINT FINAL TEST RESULTS
# ============================================================

print("\n" + "=" * 90)
print("FINAL TEST PERFORMANCE: XGBOOST BASELINE")
print("=" * 90)

print(f"Accuracy          : {accuracy:.6f}")
print(f"Precision         : {precision:.6f}")
print(f"Recall            : {recall:.6f}")
print(f"F1-score          : {f1:.6f}")
print(f"ROC-AUC           : {roc_auc:.6f}")
print(f"Specificity       : {specificity:.6f}")
print(f"False Positive Rate: {false_positive_rate:.6f}")

print("\nConfusion Matrix:")
print(cm)

print("\nConfusion Matrix Interpretation:")
print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)


# ============================================================
# ATTACK-CATEGORY DETECTION PERFORMANCE
# ============================================================

family_frame = pd.DataFrame({
    "Label": labels_test,
    "Actual_Target": y_test,
    "Predicted_Target": predictions
})

family_results = []

for family, group in family_frame.groupby("Label"):

    if family.upper() == "BENIGN":
        continue

    detected = int(
        (group["Predicted_Target"] == 1).sum()
    )

    total = len(group)

    family_results.append({
        "attack_category": family,
        "test_records": total,
        "detected_as_attack": detected,
        "missed_as_benign": total - detected,
        "attack_detection_recall": (
            detected / total if total else 0.0
        )
    })

family_df = pd.DataFrame(family_results)

family_df = family_df.sort_values(
    by="attack_detection_recall",
    ascending=True
).reset_index(drop=True)

family_df.to_csv(
    FAMILY_FILE,
    index=False
)

print("\nATTACK-CATEGORY TEST RESULTS")
print("=" * 90)

print(
    family_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ============================================================
# SAVE FINAL TEST METRICS
# ============================================================

summary = {
    "project": "CyberGuard-AI: AI-Based Network Intrusion Detection System",
    "experiment": "Experiment B - Final Test Evaluation",

    "selected_model": "XGBoost Baseline",
    "model_file": MODEL_FILE.name,

    "evaluation_type": "Reserved group-aware final test",
    "test_dataset_used_for_training": False,
    "test_dataset_used_for_model_selection": False,

    "test_records": int(len(test_df)),
    "feature_count": int(len(feature_columns)),

    "exact_duplicate_overlap": {
        "training_validation": len(overlap_train_val),
        "training_test": len(overlap_train_test),
        "validation_test": len(overlap_val_test)
    },

    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "specificity": float(specificity),
        "false_positive_rate": float(false_positive_rate)
    },

    "confusion_matrix": cm.tolist(),

    "confusion_matrix_counts": {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }
}

with open(
    METRICS_FILE,
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)


# ============================================================
# COMPLETION
# ============================================================

print("\nSAVED FINAL TEST METRICS:")
print(METRICS_FILE)

print("\nSAVED ATTACK-CATEGORY TEST RESULTS:")
print(FAMILY_FILE)

print("\n" + "=" * 90)
print("FINAL TEST EVALUATION COMPLETED.")
print("Selected model: XGBoost Baseline")
print("Test dataset was not used for training or model selection.")
print("No model parameters were changed using test results.")
print("=" * 90)
