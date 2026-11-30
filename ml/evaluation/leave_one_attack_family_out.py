
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "ml" / "data" / "processed"
RESULT_DIR = ROOT / "ml" / "evaluation" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

BENIGN_TRAIN_SIZE = 100_000
BENIGN_TEST_SIZE = 30_000

MAX_TRAIN_PER_ATTACK = 10_000
MAX_TEST_ATTACK = 50_000


def load_training_data():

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
        raise FileNotFoundError("No Monday-Thursday datasets found.")

    data = pd.concat(frames, ignore_index=True)

    return data


def sample_group(group, maximum):

    if len(group) > maximum:
        return group.sample(
            n=maximum,
            random_state=RANDOM_STATE
        )

    return group


def build_model():

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            XGBClassifier(
                objective="binary:logistic",
                n_estimators=100,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE
            )
        )
    ])


def main():

    print("=" * 65)
    print("LEAVE-ONE-ATTACK-FAMILY-OUT EVALUATION")
    print("=" * 65)

    data = load_training_data()

    # Select numerical features
    feature_columns = [
        column for column in data.select_dtypes(include=np.number).columns
        if column != "Target"
    ]

    data = data.replace([np.inf, -np.inf], np.nan)

    benign = data[data["Label"].str.upper() == "BENIGN"]

    attacks = data[data["Label"].str.upper() != "BENIGN"]

    # Split benign records into separate training and testing groups
    benign_train, benign_test = train_test_split(
        benign,
        test_size=BENIGN_TEST_SIZE,
        train_size=BENIGN_TRAIN_SIZE,
        random_state=RANDOM_STATE
    )

    attack_families = sorted(attacks["Label"].unique())

    results = []

    print("\nAttack families to evaluate:", len(attack_families))

    for family in attack_families:

        print("\n" + "=" * 65)
        print("HELD-OUT ATTACK FAMILY:", family)
        print("=" * 65)

        heldout_attack = attacks[attacks["Label"] == family]

        if len(heldout_attack) < 10:
            print("Skipping: insufficient records.")
            continue

        # Other attack families are available for training
        other_attacks = attacks[attacks["Label"] != family]

        # Limit the number of records from each other attack family
        sampled_groups = []

        for _, group in other_attacks.groupby("Label"):

            sampled_groups.append(
                sample_group(group, MAX_TRAIN_PER_ATTACK)
            )

        training_attacks = pd.concat(
            sampled_groups,
            ignore_index=True
        )

        # Sample held-out attack records for testing
        heldout_attack = sample_group(
            heldout_attack,
            MAX_TEST_ATTACK
        )

        # Construct binary training dataset
        train_data = pd.concat(
            [benign_train, training_attacks],
            ignore_index=True
        )

        X_train = train_data[feature_columns]
        y_train = (
            train_data["Label"].str.upper().ne("BENIGN").astype(int)
        )

        # Construct test dataset: BENIGN + unseen attack family
        test_data = pd.concat(
            [benign_test, heldout_attack],
            ignore_index=True
        )

        X_test = test_data[feature_columns]
        y_test = (
            test_data["Label"].str.upper().ne("BENIGN").astype(int)
        )

        model = build_model()

        print("Training records:", len(X_train))
        print("Testing records:", len(X_test))

        model.fit(X_train, y_train)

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

        print("\nAccuracy :", round(accuracy * 100, 2), "%")
        print("Precision:", round(precision * 100, 2), "%")
        print("Recall   :", round(recall * 100, 2), "%")
        print("F1-score :", round(f1, 4))

        print("\nConfusion matrix:")
        print(matrix)

        results.append({
            "Held-Out Attack": family,
            "Training Records": len(X_train),
            "Testing Records": len(X_test),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "True Negatives": int(matrix[0, 0]),
            "False Positives": int(matrix[0, 1]),
            "False Negatives": int(matrix[1, 0]),
            "True Positives": int(matrix[1, 1])
        })

    results_df = pd.DataFrame(results)

    output_file = (
        RESULT_DIR / "leave_one_attack_family_out_results.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("FINAL ATTACK FAMILY COMPARISON")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    main()
