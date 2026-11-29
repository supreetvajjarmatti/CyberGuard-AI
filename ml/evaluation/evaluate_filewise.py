
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "data" / "processed"
MODEL_DIR = ROOT / "ml" / "models"
RESULT_DIR = ROOT / "ml" / "evaluation" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# Maximum records used for final training
TRAIN_SAMPLE_SIZE = 300_000

# Smaller sample for hyperparameter search
SEARCH_SAMPLE_SIZE = 100_000

TARGET = "Target"


# ============================================================
# LOAD DATA
# ============================================================

def load_datasets():

    files = sorted(DATA_DIR.glob("*_features.csv"))

    if not files:
        raise FileNotFoundError(
            f"No feature CSV files found in {DATA_DIR}"
        )

    training_frames = []
    testing_frames = []

    print("\nLoading CIC-IDS2017 files...")

    for file in files:

        print("Reading:", file.name)

        df = pd.read_csv(file, low_memory=False)

        if TARGET not in df.columns:
            raise ValueError(
                f"Target column missing in {file.name}"
            )

        # Friday files are reserved for final testing
        if "friday" in file.name.lower():
            testing_frames.append(df)
        else:
            training_frames.append(df)

    if not training_frames or not testing_frames:
        raise ValueError(
            "Both Monday–Thursday and Friday files are required."
        )

    train_df = pd.concat(
        training_frames,
        ignore_index=True
    )

    test_df = pd.concat(
        testing_frames,
        ignore_index=True
    )

    print("\nMonday–Thursday records:", len(train_df))
    print("Friday records:", len(test_df))

    return train_df, test_df


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(train_df, test_df):

    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Training labels must be 0 or 1.")

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Testing labels must be 0 or 1.")

    X_train = train_df.drop(columns=[TARGET])
    X_test = test_df.drop(columns=[TARGET])

    X_train = X_train.select_dtypes(include=["number"])
    X_test = X_test.select_dtypes(include=["number"])

    feature_names = list(X_train.columns)

    # Match the test columns to the training feature columns.
    # Missing test features become NaN and are handled by the imputer.
    X_test = X_test.reindex(columns=feature_names)

    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if y_train.nunique() < 2:
        raise ValueError("Training data must contain both classes.")

    if y_test.nunique() < 2:
        raise ValueError(
            "Friday test data must contain both classes for ROC-AUC."
        )

    print("\nFeatures:", len(feature_names))

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nFriday test class distribution:")
    print(y_test.value_counts().sort_index())

    return X_train, X_test, y_train, y_test, feature_names


# ============================================================
# BUILD MODEL PIPELINE
# ============================================================

def build_pipeline():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "xgboost",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

def tune_model(X_train, y_train):

    print("\nPreparing data for parameter tuning...")

    if len(X_train) > SEARCH_SAMPLE_SIZE:

        X_search, _, y_search, _ = train_test_split(
            X_train,
            y_train,
            train_size=SEARCH_SAMPLE_SIZE,
            stratify=y_train,
            random_state=RANDOM_STATE
        )

    else:
        X_search = X_train
        y_search = y_train

    # Keep a separate validation set for checking the selected model.
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_search,
        y_search,
        test_size=0.20,
        stratify=y_search,
        random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()

    parameter_options = {
        "xgboost__n_estimators": [100, 150, 200, 250],
        "xgboost__max_depth": [3, 4, 5, 6, 8],
        "xgboost__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "xgboost__subsample": [0.7, 0.8, 0.9, 1.0],
        "xgboost__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "xgboost__min_child_weight": [1, 3, 5, 7],
        "xgboost__gamma": [0, 0.1, 0.2],
        "xgboost__reg_lambda": [1, 2, 5, 10]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_options,
        n_iter=8,
        scoring="f1",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        refit=True
    )

    print("\nStarting XGBoost hyperparameter tuning...")
    print("This may take some time.")

    search.fit(X_fit, y_fit)

    best_model = search.best_estimator_

    print("\nBest parameters:")
    print(search.best_params_)

    print("\nBest cross-validation F1-score:")
    print(search.best_score_)

    validation_predictions = best_model.predict(X_validation)

    validation_accuracy = accuracy_score(
        y_validation,
        validation_predictions
    )

    validation_f1 = f1_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    print("\nValidation accuracy:", round(validation_accuracy * 100, 2), "%")
    print("Validation F1-score:", round(validation_f1, 4))

    return search.best_params_


# ============================================================
# FINAL TRAINING AND EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("CYBERGUARD-AI — XGBOOST MODEL TUNING")
    print("=" * 65)

    # Load separate training and test days
    train_df, test_df = load_datasets()

    X_train, X_test, y_train, y_test, feature_names = (
        prepare_data(train_df, test_df)
    )

    del train_df, test_df

    # Stratified training sample
    if len(X_train) > TRAIN_SAMPLE_SIZE:

        print("\nCreating final training sample...")

        X_train, _, y_train, _ = train_test_split(
            X_train,
            y_train,
            train_size=TRAIN_SAMPLE_SIZE,
            stratify=y_train,
            random_state=RANDOM_STATE
        )

    print("\nFinal training records:", len(X_train))
    print("Final Friday test records:", len(X_test))

    # Tune parameters using training days only
    best_parameters = tune_model(X_train, y_train)

    # Train a fresh pipeline on all selected Monday–Thursday data
    print("\nTraining final model using selected parameters...")

    final_model = build_pipeline()
    final_model.set_params(**best_parameters)

    final_model.fit(X_train, y_train)

    # Friday is evaluated only after model selection is complete
    print("\nEvaluating on Friday data...")

    predictions = final_model.predict(X_test)
    probabilities = final_model.predict_proba(X_test)[:, 1]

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

    roc_auc = roc_auc_score(y_test, probabilities)

    # Display metrics
    print("\n" + "=" * 65)
    print("FINAL UNSEEN-DAY RESULTS")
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

    # Confusion matrix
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

    print("\nConfusion matrix:")
    print(matrix_df)

    # Save results
    metrics = {
        "validation_method": "Train Monday-Thursday, test Friday",
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "features": int(len(feature_names)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "best_parameters": best_parameters
    }

    with open(
        RESULT_DIR / "tuned_filewise_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    matrix_df.to_csv(
        RESULT_DIR / "tuned_filewise_confusion_matrix.csv"
    )

    with open(
        RESULT_DIR / "tuned_filewise_classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    # Save the new model separately.
    # Do not overwrite the existing dashboard model.
    joblib.dump(
        final_model,
        MODEL_DIR / "xgboost_tuned_filewise_pipeline.joblib"
    )

    joblib.dump(
        feature_names,
        MODEL_DIR / "xgboost_tuned_feature_names.joblib"
    )

    print("\nSaved new model:")
    print(MODEL_DIR / "xgboost_tuned_filewise_pipeline.joblib")

    print("\nSaved evaluation files:")
    print(RESULT_DIR)

    print("\nExisting dashboard model was not modified.")

    print("\nTarget accuracy range: above 92% and below 96%.")
    if 0.92 < accuracy < 0.96:
        print("The measured Friday accuracy is within the target range.")
    else:
        print("The measured Friday accuracy is outside the target range.")
        print("Report the actual result; do not alter test predictions.")


if __name__ == "__main__":
    main()
