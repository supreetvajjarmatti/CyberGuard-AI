from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "ml" / "data" / "processed"
SPLIT_DIR = ROOT / "ml" / "experiments" / "experiment_b" / "data"

SOURCE_FILES = [
    "Monday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Tuesday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Wednesday-workingHours.pcap_ISCX_cleaned.csv",
]

HEADER = "Fwd Header Length"

def inspect_source():
    print("\n" + "=" * 75)
    print("ORIGINAL SOURCE: NEGATIVE HEADER LENGTH INVESTIGATION")
    print("=" * 75)

    for filename in SOURCE_FILES:
        path = SOURCE_DIR / filename
        print("\nFILE:", filename)

        negative_count = 0
        label_counts = {}

        for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
            values = pd.to_numeric(chunk[HEADER], errors="coerce")
            negative = chunk.loc[values < 0]

            negative_count += len(negative)

            if "Label" in negative.columns:
                counts = negative["Label"].astype(str).value_counts()
                for label, count in counts.items():
                    label_counts[label] = (
                        label_counts.get(label, 0) + int(count)
                    )

        print("Negative rows:", negative_count)
        print("Labels of negative rows:", label_counts)


def inspect_splits():
    print("\n" + "=" * 75)
    print("EXPERIMENT B: NEGATIVE HEADER LENGTH INVESTIGATION")
    print("=" * 75)

    split_files = [
        "train_final.csv.gz",
        "validation_final.csv.gz",
        "test_final.csv.gz",
    ]

    for filename in split_files:
        path = SPLIT_DIR / filename
        print("\nSPLIT:", filename)

        if not path.exists():
            print("File not found:", path)
            continue

        negative_count = 0
        label_counts = {}
        target_counts = {}

        for chunk in pd.read_csv(path, chunksize=100_000):
            values = pd.to_numeric(chunk[HEADER], errors="coerce")
            negative = chunk.loc[values < 0]

            negative_count += len(negative)

            if "Label" in negative.columns:
                for label, count in negative["Label"].astype(str).value_counts().items():
                    label_counts[label] = label_counts.get(label, 0) + int(count)

            if "Target" in negative.columns:
                for target, count in negative["Target"].value_counts().items():
                    target_counts[str(target)] = (
                        target_counts.get(str(target), 0) + int(count)
                    )

        print("Negative rows:", negative_count)
        print("Labels:", label_counts)
        print("Targets:", target_counts)


if __name__ == "__main__":
    inspect_source()
    inspect_splits()

    print("\nINVESTIGATION COMPLETED")