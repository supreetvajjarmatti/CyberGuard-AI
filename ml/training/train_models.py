
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"
RESULT_DIR = PROJECT_ROOT / "ml" / "evaluation" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_SIZE = 300_000
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# LOAD ALL DATASETS
# ============================================================

def load_training_data():

    files = sorted(DATA_DIR.glob("*_features.csv"))

    if not files:
        raise FileNotFoundError(
            f"No feature files found in: {DATA_DIR}"
        )

    frames = []

    print("\nLoading CIC-IDS2017 datasets...")

    for file in files:

        print("Loading:", file.name)

        df = pd.read_csv(file, low_memory=False)

        if "Target" not in df.columns:
            raise ValueError(
                f"Target column missing in {file.name}"
            )

        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    print("\nTotal records:", f"{len(data):,}")

    return data


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(df):

    if "Target" not in df.columns:
        raise ValueError("Target column not found.")

    y = df["Target"].astype(int)

    X = df.drop(columns=["Target"])

    X = X.select_dtypes(include=[np.number])

    X = X.replace([np.inf, -np.inf], np.nan)

    if X.shape[1] == 0:
        raise ValueError("No numeric features found.")

    if y.nunique() != 2:
        raise ValueError("Target must contain BENIGN and ATTACK.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    print("\nFeature count:", X.shape[1])
    print("BENIGN records:", int((y == 0).sum()))
    print("ATTACK records:", int((y == 1).sum()))

    return X, y


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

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

    roc_auc = roc_auc_score(y_test, probabilities)

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    print("\nClassification report:")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )

    print(report)

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc
    }


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    print("=" * 65)
    print("CYBERGUARD-AI MODEL TRAINING")
    print("=" * 65)

    # 1. Load all eight files

    df = load_training_data()

    # 2. Stratified sampling

    if len(df) > SAMPLE_SIZE:

        print("\nCreating stratified sample...")

        df, _ = train_test_split(
            df,
            train_size=SAMPLE_SIZE,
            stratify=df["Target"],
            random_state=RANDOM_STATE
        )

    print("\nSample size:", len(df))

    # 3. Prepare features

    X, y = prepare_data(df)

    feature_names = list(X.columns)

    # 4. Split BEFORE fitting imputation

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    del df, X, y

    # 5. Define model pipelines

    logistic_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    decision_tree = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            DecisionTreeClassifier(
                max_depth=20,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE
            )
        )
    ])

    xgb_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            XGBClassifier(
                n_estimators=100,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                tree_method="hist"
            )
        )
    ])

    models = [
        ("Logistic Regression", logistic_model),
        ("Decision Tree", decision_tree),
        ("Random Forest", random_forest),
        ("XGBoost", xgb_model)
    ]

    # 6. Train and evaluate

    results = []

    trained_models = {}

    for name, model in models:

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            name,
            model,
            X_test,
            y_test
        )

        results.append(metrics)

        trained_models[name] = model

    # 7. Save XGBoost pipeline

    final_model = trained_models["XGBoost"]

    model_path = MODEL_DIR / "xgboost_model.joblib"

    joblib.dump(final_model, model_path)

    # Save feature names

    feature_path = MODEL_DIR / "feature_names.joblib"

    joblib.dump(feature_names, feature_path)

    # Save standalone scaler for the Logistic Regression model

    scaler_path = MODEL_DIR / "scaler.joblib"

    joblib.dump(
        trained_models["Logistic Regression"].named_steps["scaler"],
        scaler_path
    )

    # 8. Save model comparison

    results_df = pd.DataFrame(results)

    results_path = MODEL_DIR / "model_comparison.csv"

    results_df.to_csv(results_path, index=False)

    print("\nMODEL COMPARISON")

    print(results_df.to_string(index=False))

    # 9. Save XGBoost confusion matrix

    predictions = final_model.predict(X_test)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual BENIGN", "Actual ATTACK"],
        columns=["Predicted BENIGN", "Predicted ATTACK"]
    )

    matrix_path = RESULT_DIR / "training_confusion_matrix.csv"

    matrix_df.to_csv(matrix_path)

    print("\nXGBoost confusion matrix:")
    print(matrix_df)

    # 10. Save classification report

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )

    report_path = RESULT_DIR / "training_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # 11. Final summary

    print("\n" + "=" * 65)
    print("CYBERGUARD-AI TRAINING COMPLETED")
    print("=" * 65)

    print("Model:", model_path)
    print("Features:", feature_path)
    print("Comparison:", results_path)
    print("Confusion matrix:", matrix_path)
    print("Classification report:", report_path)

    print("\nExisting model file has been updated.")
    print("All preprocessing is now included in the saved XGBoost pipeline.")


if __name__ == "__main__":
    main()
