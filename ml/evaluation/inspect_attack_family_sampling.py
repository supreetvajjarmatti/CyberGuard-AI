
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ml" / "data" / "processed"

SAMPLE_SIZE = 300_000
RANDOM_STATE = 42


def main():

    files = sorted(DATA_DIR.glob("*_cleaned.csv"))

    training_labels = []
    testing_labels = []

    print("\nReading original attack labels...")

    for file in files:

        labels = pd.read_csv(
            file,
            usecols=["Label"]
        )

        labels["Label"] = labels["Label"].astype(str).str.strip()

        print(f"\n{file.name}")
        print(labels["Label"].value_counts().to_string())

        if "friday" in file.name.lower():
            testing_labels.append(labels)
        else:
            training_labels.append(labels)

    train_df = pd.concat(
        training_labels,
        ignore_index=True
    )

    friday_df = pd.concat(
        testing_labels,
        ignore_index=True
    )

    # Reproduce the binary target used by the training pipeline
    train_target = (
        train_df["Label"].str.upper().ne("BENIGN").astype(int)
    )

    print("\n" + "=" * 60)
    print("COMPLETE MONDAY-THURSDAY ATTACK DISTRIBUTION")
    print("=" * 60)

    print(train_df["Label"].value_counts().to_string())

    # Reproduce the exact stratified sampling approach
    if len(train_df) > SAMPLE_SIZE:

        selected_indices, _ = train_test_split(
            np.arange(len(train_df)),
            train_size=SAMPLE_SIZE,
            stratify=train_target,
            random_state=RANDOM_STATE
        )

        sampled_labels = train_df.iloc[selected_indices]["Label"]

    else:
        sampled_labels = train_df["Label"]

    print("\n" + "=" * 60)
    print("ATTACK DISTRIBUTION IN 300,000 SAMPLE")
    print("=" * 60)

    print(sampled_labels.value_counts().to_string())

    print("\n" + "=" * 60)
    print("FRIDAY UNSEEN ATTACK DISTRIBUTION")
    print("=" * 60)

    print(friday_df["Label"].value_counts().to_string())

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
