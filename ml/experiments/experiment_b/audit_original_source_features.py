from pathlib import Path
import json
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_DIR / "ml" / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "ml" / "experiments" / "experiment_b" / "results_final"

FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_cleaned.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX_cleaned.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX_cleaned.csv",
    "Monday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Tuesday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Wednesday-workingHours.pcap_ISCX_cleaned.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX_cleaned.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX_cleaned.csv",
]

PAIRS = [
    ("Fwd PSH Flags", "SYN Flag Count"),
    ("Fwd URG Flags", "CWE Flag Count"),
    ("RST Flag Count", "ECE Flag Count"),
    ("Fwd Header Length", "Fwd Header Length.1"),
]

HEADER_COLUMNS = [
    "Fwd Header Length",
    "Fwd Header Length.1",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for filename in FILES:
        path = DATA_DIR / filename

        print("\n" + "=" * 80)
        print("FILE:", filename)
        print("=" * 80)

        if not path.exists():
            print("FILE NOT FOUND:", path)
            results.append({"file": filename, "error": "File not found"})
            continue

        stats = {
            "file": filename,
            "rows": 0,
            "labels": {},
            "pairs": {},
            "headers": {},
        }

        for left, right in PAIRS:
            stats["pairs"][f"{left} == {right}"] = {
                "equal": 0,
                "different": 0,
                "missing": 0,
            }

        for col in HEADER_COLUMNS:
            stats["headers"][col] = {
                "negative": 0,
                "missing": 0,
                "minimum": None,
                "maximum": None,
            }

        for chunk in pd.read_csv(
            path,
            chunksize=100_000,
            low_memory=False,
        ):
            stats["rows"] += len(chunk)

            label_col = "Label" if "Label" in chunk.columns else None
            if label_col:
                counts = chunk[label_col].astype(str).value_counts()
                for label, count in counts.items():
                    stats["labels"][label] = (
                        stats["labels"].get(label, 0) + int(count)
                    )

            for left, right in PAIRS:
                key = f"{left} == {right}"

                if left not in chunk.columns or right not in chunk.columns:
                    stats["pairs"][key]["missing"] += len(chunk)
                    continue

                a = pd.to_numeric(chunk[left], errors="coerce")
                b = pd.to_numeric(chunk[right], errors="coerce")

                missing = a.isna() | b.isna()
                equal = a.eq(b) & ~missing
                different = ~a.eq(b) & ~missing

                stats["pairs"][key]["equal"] += int(equal.sum())
                stats["pairs"][key]["different"] += int(different.sum())
                stats["pairs"][key]["missing"] += int(missing.sum())

            for col in HEADER_COLUMNS:
                if col not in chunk.columns:
                    continue

                values = pd.to_numeric(chunk[col], errors="coerce")
                valid = values.dropna()

                stats["headers"][col]["negative"] += int((valid < 0).sum())
                stats["headers"][col]["missing"] += int(values.isna().sum())

                if not valid.empty:
                    current_min = float(valid.min())
                    current_max = float(valid.max())

                    old_min = stats["headers"][col]["minimum"]
                    old_max = stats["headers"][col]["maximum"]

                    stats["headers"][col]["minimum"] = (
                        current_min if old_min is None
                        else min(old_min, current_min)
                    )
                    stats["headers"][col]["maximum"] = (
                        current_max if old_max is None
                        else max(old_max, current_max)
                    )

        print("Total rows:", stats["rows"])
        print("Labels:", stats["labels"])

        print("\nFEATURE PAIR CHECKS")
        for pair, values in stats["pairs"].items():
            print(pair, values)

        print("\nHEADER LENGTH CHECKS")
        for col, values in stats["headers"].items():
            print(col, values)

        results.append(stats)

    output_file = OUTPUT_DIR / "original_source_feature_audit.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 80)
    print("AUDIT COMPLETED")
    print("Saved report:", output_file)
    print("=" * 80)


if __name__ == "__main__":
    main()