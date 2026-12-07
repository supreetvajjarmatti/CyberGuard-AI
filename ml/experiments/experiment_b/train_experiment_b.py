
from pathlib import Path
import gc
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"

# Separate final outputs to preserve previous experiments
MODEL_DIR = (
    ROOT / "ml" / "experiments" / "experiment_b" / "models_final"
)

RESULT_DIR = (
    ROOT / "ml" / "experiments" / "experiment_b" / "results_final"
)

TRAIN_FILE = DATA_DIR / "train_final.csv.gz"
VALIDATION_FILE = DATA_DIR / "validation_final.csv.gz"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
EXPECTED_FEATURES = 78


# ============================================================
# LOAD FINAL TRAINING AND VALIDATION DATA
# ============================================================

print("\nCYBERGUARD-AI: EXPERIMENT B FINAL MODEL TRAINING")
print("=" * 95)

for file_path in [TRAIN_FILE, VALIDATION_FILE]:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required dataset not found: {file_path}"
        )

train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
val_df = pd.read_csv(VALIDATION_FILE, low_memory=False)

required_columns = {"Label", "Target"}

if not required_columns.issubset(train_df.columns):
    raise ValueError(
        "Training dataset is missing Label or Target."
    )

if not required_columns.issubset(val_df.columns):
    raise ValueError(
        "Validation dataset is missing Label or Target."
    )

feature_columns = [
    c for c in train_df.columns
    if c not in ["Label", "Target"]
]

validation_features = [
    c for c in val_df.columns
    if c not in ["Label", "Target"]
]

if len(feature_columns) != EXPECTED_FEATURES:
    raise ValueError(
        f"Expected {EXPECTED_FEATURES} training features, "
        f"found {len(feature_columns)}."
    )

if feature_columns != validation_features:
    raise ValueError(
        "Training and validation feature columns do not match."
    )

X_train = train_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
).replace([np.inf, -np.inf], np.nan)

X_val = val_df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
).replace([np.inf, -np.inf], np.nan)

y_train = pd.to_numeric(
    train_df["Target"],
    errors="raise"
).astype(int).reset_index(drop=True)

y_val = pd.to_numeric(
    val_df["Target"],
    errors="raise"
).astype(int).reset_index(drop=True)

label_train = (
    train_df["Label"]
    .astype(str)
    .str.strip()
    .reset_index(drop=True)
)

label_val = (
    val_df["Label"]
    .astype(str)
    .str.strip()
    .reset_index(drop=True)
)

X_train = X_train.reset_index(drop=True)
X_val = X_val.reset_index(drop=True)

# Binary target validation
if not set(y_train.unique()).issubset({0, 1}):
    raise ValueError("Training Target must contain only 0 and 1.")

if not set(y_val.unique()).issubset({0, 1}):
    raise ValueError("Validation Target must contain only 0 and 1.")

if set(y_train.unique()) != {0, 1}:
    raise ValueError("Training dataset must contain both classes.")

if set(y_val.unique()) != {0, 1}:
    raise ValueError("Validation dataset must contain both classes.")

# Verify Label-to-Target consistency
if not (
    (label_train.str.upper() == "BENIGN")
    == (y_train == 0)
).all():
    raise ValueError(
        "Training Label and Target values are inconsistent."
    )

if not (
    (label_val.str.upper() == "BENIGN")
    == (y_val == 0)
).all():
    raise ValueError(
        "Validation Label and Target values are inconsistent."
    )

print("Training records:", f"{len(X_train):,}")
print("Validation records:", f"{len(X_val):,}")
print("Network features:", len(feature_columns))
print("Training attack categories:", label_train.nunique())
print("Validation attack categories:", label_val.nunique())

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index().to_string())

print("\nValidation target distribution:")
print(y_val.value_counts().sort_index().to_string())

print("\nValidation attack-category distribution:")
print(label_val.value_counts().to_string())


# ============================================================
# VERIFY EXACT FEATURE-GROUP SEPARATION
# ============================================================

print("\nVERIFYING FINAL GROUP-AWARE SPLIT")
print("-" * 80)

train_hashes = pd.util.hash_pandas_object(
    X_train,
    index=False
)

validation_hashes = pd.util.hash_pandas_object(
    X_val,
    index=False
)

shared_hashes = set(train_hashes).intersection(
    set(validation_hashes)
)

print("Shared exact feature hashes:", len(shared_hashes))

if shared_hashes:
    raise RuntimeError(
        "Exact duplicate features found across training "
        "and validation."
    )

print("Exact duplicate separation verified.")


# ============================================================
# FAMILY-WEIGHTED SAMPLE WEIGHTS
# ============================================================

def create_family_weights(category_labels):

    category_labels = category_labels.reset_index(drop=True)

    benign_mask = (
        category_labels.str.upper() == "BENIGN"
    )

    attack_mask = ~benign_mask

    attack_families = category_labels[
        attack_mask
    ].nunique()

    if attack_families == 0:
        raise ValueError("No attack categories found.")

    weights = np.zeros(
        len(category_labels),
        dtype=np.float64
    )

    benign_count = int(benign_mask.sum())

    if benign_count:
        weights[benign_mask.to_numpy()] = (
            0.5 / benign_count
        )

    for family in category_labels[attack_mask].unique():

        family_mask = category_labels == family

        family_count = int(family_mask.sum())

        weights[family_mask.to_numpy()] = (
            0.5 / (attack_families * family_count)
        )

    weights = weights * (
        len(weights) / weights.sum()
    )

    return weights


train_weights = create_family_weights(label_train)

print("\nSample-weight verification:")
print("Minimum weight:", round(float(train_weights.min()), 6))
print("Maximum weight:", round(float(train_weights.max()), 6))
print("Average weight:", round(float(train_weights.mean()), 6))


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models():

    return {
        "Logistic_Regression": (
            LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                random_state=RANDOM_SEED
            ),
            True
        ),

        "Decision_Tree": (
            DecisionTreeClassifier(
                random_state=RANDOM_SEED,
                min_samples_leaf=2
            ),
            False
        ),

        "Random_Forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=RANDOM_SEED
            ),
            False
        ),

        "XGBoost": (
            XGBClassifier(
                n_estimators=250,
                max_depth=8,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=1.0,
                min_child_weight=3,
                reg_lambda=2,
                gamma=0.1,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_SEED
            ),
            False
        ),

        "ANN_MLP": (
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                batch_size=512,
                learning_rate_init=0.001,
                max_iter=30,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                random_state=RANDOM_SEED,
                verbose=False
            ),
            True
        )
    }


# ============================================================
# PIPELINE CREATION
# ============================================================

def create_pipeline(estimator, use_scaling):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if use_scaling:
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(
        ("model", estimator)
    )

    return Pipeline(steps)


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model):

    predictions = model.predict(X_val).astype(int)

    probabilities = model.predict_proba(X_val)[:, 1]

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    metrics = {
        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),

        "precision": float(
            precision_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_val,
                probabilities
            )
        ),

        "confusion_matrix": cm.tolist()
    }

    return metrics, predictions


# ============================================================
# TRAIN FIVE MODELS WITH TWO STRATEGIES
# ============================================================

results = []
family_results = []

model_number = 0
total_models = 10

model_definitions = build_models()

for model_name, (base_estimator, use_scaling) in model_definitions.items():

    for strategy in ["Baseline", "Family_Weighted"]:

        model_number += 1

        print("\n" + "=" * 95)
        print(
            f"MODEL {model_number}/{total_models}: "
            f"{model_name} | {strategy}"
        )
        print("=" * 95)

        # Fresh estimator for each experiment
        estimator = clone(base_estimator)

        model = create_pipeline(
            estimator,
            use_scaling
        )

        start_time = time.time()

        if strategy == "Baseline":

            model.fit(
                X_train,
                y_train
            )

        else:

            model.fit(
                X_train,
                y_train,
                model__sample_weight=train_weights
            )

        training_seconds = time.time() - start_time

        metrics, predictions = evaluate_model(model)

        metrics["model"] = model_name
        metrics["strategy"] = strategy

        metrics["training_seconds"] = round(
            training_seconds,
            2
        )

        results.append(metrics)

        # Save final model separately from previous experiments
        model_filename = (
            f"{model_name.lower()}_{strategy.lower()}.joblib"
        )

        model_path = MODEL_DIR / model_filename

        joblib.dump(model, model_path)

        print("\nValidation metrics:")
        print(f"Accuracy : {metrics['accuracy']:.5f}")
        print(f"Precision: {metrics['precision']:.5f}")
        print(f"Recall   : {metrics['recall']:.5f}")
        print(f"F1-score : {metrics['f1_score']:.5f}")
        print(f"ROC-AUC  : {metrics['roc_auc']:.5f}")
        print(f"Training time: {training_seconds:.2f} seconds")

        print("\nConfusion matrix:")
        print(np.array(metrics["confusion_matrix"]))

        # Binary attack detection recall for each attack category
        family_frame = pd.DataFrame({
            "Label": label_val,
            "Actual_Target": y_val,
            "Predicted_Target": predictions
        })

        for family, group in family_frame.groupby("Label"):

            if family.upper() == "BENIGN":
                continue

            detected = int(
                (group["Predicted_Target"] == 1).sum()
            )

            total = len(group)

            family_recall = (
                detected / total if total else 0.0
            )

            family_results.append({
                "model": model_name,
                "strategy": strategy,
                "attack_category": family,
                "validation_records": total,
                "detected_as_attack": detected,
                "attack_detection_recall": float(family_recall)
            })

        print("\nSaved:", model_path)

        del model
        del estimator
        gc.collect()


# ============================================================
# SAVE MODEL COMPARISON RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
).reset_index(drop=True)

comparison_file = (
    RESULT_DIR / "model_comparison_validation_final.csv"
)

results_df.to_csv(
    comparison_file,
    index=False
)


# ============================================================
# SAVE ATTACK-CATEGORY RESULTS
# ============================================================

family_df = pd.DataFrame(family_results)

family_file = (
    RESULT_DIR / "attack_family_validation_final.csv"
)

family_df.to_csv(
    family_file,
    index=False
)


# ============================================================
# SAVE EXPERIMENT SUMMARY
# ============================================================

summary = {
    "project": "CyberGuard-AI: AI-Based Network Intrusion Detection System",
    "experiment": "Experiment B - Final Group-Aware Evaluation",

    "evaluation_method": (
        "StratifiedGroupKFold-based training and validation"
    ),

    "training_dataset": str(TRAIN_FILE),
    "validation_dataset": str(VALIDATION_FILE),

    "test_dataset_used": False,

    "training_records": int(len(X_train)),
    "validation_records": int(len(X_val)),

    "feature_count": int(len(feature_columns)),

    "training_attack_categories": int(
        label_train.nunique()
    ),

    "validation_attack_categories": int(
        label_val.nunique()
    ),

    "exact_duplicate_overlap": int(
        len(shared_hashes)
    ),

    "training_target_distribution": {
        str(k): int(v)
        for k, v in y_train.value_counts().sort_index().items()
    },

    "validation_target_distribution": {
        str(k): int(v)
        for k, v in y_val.value_counts().sort_index().items()
    },

    "models": results
}

summary_file = (
    RESULT_DIR / "experiment_b_final_validation_summary.json"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)


# ============================================================
# FINAL MODEL COMPARISON
# ============================================================

print("\n" + "=" * 105)
print("EXPERIMENT B: FINAL GROUP-AWARE VALIDATION COMPARISON")
print("=" * 105)

display_columns = [
    "model",
    "strategy",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "training_seconds"
]

print(
    results_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ============================================================
# FINAL ATTACK-CATEGORY COMPARISON
# ============================================================

print("\nATTACK-CATEGORY VALIDATION RESULTS")
print("=" * 105)

print(
    family_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ============================================================
# OUTPUT FILES
# ============================================================

print("\nSAVED FINAL MODELS:")
print(MODEL_DIR)

print("\nSAVED MODEL COMPARISON:")
print(comparison_file)

print("\nSAVED ATTACK-CATEGORY RESULTS:")
print(family_file)

print("\nSAVED JSON SUMMARY:")
print(summary_file)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 95)
print("ALL 10 FINAL MODEL CONFIGURATIONS TRAINED SUCCESSFULLY.")
print("Final group-aware validation completed.")
print("Exact feature-group overlap between training and validation: 0.")
print("The independent final test dataset was NOT loaded or evaluated.")
print("=" * 95)
