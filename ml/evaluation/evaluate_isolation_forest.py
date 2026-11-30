
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "data" / "processed"
RESULT_DIR = ROOT / "ml" / "evaluation" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

BENIGN_TRAIN_SIZE = 50_000
BENIGN_CALIBRATION_SIZE = 10_000
BENIGN_TEST_SIZE = 30_000

MAX_ATTACK_TEST_SIZE = 50_000

TARGET_FALSE_POSITIVE_RATE = 0.01


def load_data():

    files = sorted(DATA_DIR.glob("*_cleaned.csv"))

    frames = []

    for file in files:

        if "friday" in file.name.lower():
            continue

        print("Loading:", file.name)

        df = pd.read_csv(file, low_memory=False)

        df["Label"] = df["Label"].astype(str).str.strip()

        frames.append(df)

    if not frames:
        raise FileNotFoundError("No Monday-Thursday files found.")

    return pd.concat(frames, ignore_index=True)


def main():

    print("=" * 65)
    print("CYBERGUARD-AI - ISOLATION FOREST EVALUATION")
    print("=" * 65)

    data = load_data()

    feature_columns = [
        column
        for column in data.select_dtypes(include=np.number).columns
        if column != "Target"
    ]

    data[feature_columns] = data[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    benign = data[
        data["Label"].str.upper() == "BENIGN"
    ]

    attacks = data[
        data["Label"].str.upper() != "BENIGN"
    ]

    # --------------------------------------------------------
    # Split benign traffic into independent groups
    # --------------------------------------------------------

    benign_pool, _ = train_test_split(
        benign,
        train_size=(
            BENIGN_TRAIN_SIZE
            + BENIGN_CALIBRATION_SIZE
            + BENIGN_TEST_SIZE
        ),
        random_state=RANDOM_STATE
    )

    benign_train, benign_remaining = train_test_split(
        benign_pool,
        train_size=BENIGN_TRAIN_SIZE,
        test_size=(
            BENIGN_CALIBRATION_SIZE
            + BENIGN_TEST_SIZE
        ),
        random_state=RANDOM_STATE
    )

    benign_calibration, benign_test = train_test_split(
        benign_remaining,
        train_size=BENIGN_CALIBRATION_SIZE,
        test_size=BENIGN_TEST_SIZE,
        random_state=RANDOM_STATE
    )

    X_train = benign_train[feature_columns]
    X_calibration = benign_calibration[feature_columns]
    X_benign_test = benign_test[feature_columns]

    # --------------------------------------------------------
    # Fit imputer on BENIGN training data only
    # --------------------------------------------------------

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)

    X_calibration = imputer.transform(X_calibration)

    X_benign_test = imputer.transform(X_benign_test)

    # --------------------------------------------------------
    # Train Isolation Forest using BENIGN traffic only
    # --------------------------------------------------------

    model = IsolationForest(
        n_estimators=150,
        max_samples="auto",
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("\nTraining using BENIGN records only...")
    print("Training records:", len(benign_train))

    model.fit(X_train)

    # Lower scores indicate more anomalous records
    calibration_scores = model.score_samples(X_calibration)

    threshold = np.quantile(
        calibration_scores,
        TARGET_FALSE_POSITIVE_RATE
    )

    print("\nCalibrated anomaly threshold:", threshold)

    # --------------------------------------------------------
    # Evaluate benign test records
    # --------------------------------------------------------

    benign_scores = model.score_samples(X_benign_test)

    benign_predictions = (
        benign_scores < threshold
    ).astype(int)

    benign_false_positive_rate = np.mean(
        benign_predictions == 1
    )

    print(
        "\nBenign test false-positive rate:",
        round(benign_false_positive_rate * 100, 2),
        "%"
    )

    # --------------------------------------------------------
    # Evaluate each unseen attack family
    # --------------------------------------------------------

    results = []

    for family, group in attacks.groupby("Label"):

        print("\n" + "=" * 65)
        print("ATTACK FAMILY:", family)
        print("=" * 65)

        if len(group) > MAX_ATTACK_TEST_SIZE:

            group = group.sample(
                n=MAX_ATTACK_TEST_SIZE,
                random_state=RANDOM_STATE
            )

        X_attack = imputer.transform(
            group[feature_columns]
        )

        attack_scores = model.score_samples(X_attack)

        attack_predictions = (
            attack_scores < threshold
        ).astype(int)

        attack_recall = np.mean(
            attack_predictions == 1
        )

        print("Attack records:", len(group))
        print(
            "Detected:",
            int(attack_predictions.sum())
        )
        print(
            "Missed:",
            int((attack_predictions == 0).sum())
        )
        print(
            "Attack recall:",
            round(attack_recall * 100, 2),
            "%"
        )

        # Combine this attack family with the same benign test set
        y_test = np.concatenate([
            np.zeros(len(X_benign_test), dtype=int),
            np.ones(len(X_attack), dtype=int)
        ])

        predictions = np.concatenate([
            benign_predictions,
            attack_predictions
        ])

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

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        results.append({
            "Attack Family": family,
            "Attack Records": len(group),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "False Positive Rate": benign_false_positive_rate,
            "True Negatives": int(matrix[0, 0]),
            "False Positives": int(matrix[0, 1]),
            "False Negatives": int(matrix[1, 0]),
            "True Positives": int(matrix[1, 1])
        })

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    output_file = (
        RESULT_DIR / "isolation_forest_results.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("ISOLATION FOREST FINAL RESULTS")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    main()
