
from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# CYBERGUARD-AI: ORIGINAL CIC-IDS2017 SOURCE FEATURE AUDIT
# Read-only investigation. No files or models are modified.
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_DIR / "ml" / "data" / "processed"

OUTPUT_DIR = (
    PROJECT_DIR
    / "ml"
    / "experiments"
    / "experiment_b"
    / "results_final"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

CHUNK_SIZE = 100_000

print("\nCYBERGUARD-AI: ORIGINAL SOURCE FEATURE AUDIT")
print("=" * 95)

all_results = []

for filename in FILES:

    file_path = DATA_DIR / filename

    print(f"\n\nSOURCE FILE: {filename}")
    print("-" * 95)

    if not file_path.exists():
        print("FILE NOT FOUND - SKIPPING")
        continue

    pair_stats = {
        (a, b): {
            "identical_rows": 0,
            "different_rows": 0,
            "missing_comparison_rows": 0,
        }
        for a, b in PAIRS
    }

    feature_stats = {
        feature: {
            "rows": 0,
            "negative_values": 0,
            "missing_values": 0,
            "minimum": None,
            "maximum": None,
        }
        for feature in [
            "Fwd Header Length",
            "Fwd Header Length.1",
        ]
    }

    total_rows = 0
    label_counts = {}

    try:
        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk.columns = chunk.columns.str.strip()
            total_rows += len(chunk)

            # Check label distribution when available.
            if "Label" in chunk.columns:
                counts = chunk["Label"].value_counts(dropna=False)
                for label, count in counts.items():
                    label = str(label)
                    label_counts[label] = (
                        label_counts.get(label, 0) + int(count)
                    )

            # Check suspicious feature pairs.
            for col1, col2 in PAIRS:

                if col1 not in chunk.columns or col2 not in chunk.columns:
                    continue

                s1 = pd.to_numeric(chunk[col1], errors="coerce")
                s2 = pd.to_numeric(chunk[col2], errors="coerce")

                both_missing = s1.isna() & s2.isna()
                comparable = ~(s1.isna() | s2.isna())

                equal = s1.eq(s2)

                pair_stats[(col1, col2)]["identical_rows"] += int(
                    (equal & comparable).sum() + both_missing.sum()
                )

                pair_stats[(col1, col2)]["different_rows"] += int(
                    (comparable & ~equal).sum()
                )

                pair_stats[(col1, col2)]["missing_comparison_rows"] += int(
                    (~comparable & ~both_missing).sum()
                )

            # Inspect header-length data quality.
            for feature in feature_stats:

                if feature not in chunk.columns:
                    continue

                values = pd.to_numeric(
                    chunk[feature],
                    errors="coerce"
                )

                valid = values.replace(
                    [np.inf, -np.inf],
                    np.nan
                ).dropna()

                stats = feature_stats[feature]

                stats["rows"] += len(values)
                stats["negative_values"] += int((values < 0).sum())
                stats["missing_values"] += int(values.isna().sum())

                if len(valid):
                    current_min = float(valid.min())
                    current_max = float(valid.max())

                    if stats["minimum"] is None:
                        stats["minimum"] = current_min
                        stats["maximum"] = current_max
                    else:
                        stats["minimum"] = min(
                            stats["minimum"], current_min
                        )
                        stats["maximum"] = max(
                            stats["maximum"], current_max
                        )

        print("Total records:", f"{total_rows:,}")

        print("\nDUPLICATE FEATURE PAIR RESULTS")

        for pair, stats in pair_stats.items():
            print(f"\n{pair[0]} <=> {pair[1]}")
            print("Identical rows:", f'{stats["identical_rows"]:,}')
            print("Different rows:", f'{stats["different_rows"]:,}')
            print(
                "Rows with only one value missing:",
                f'{stats["missing_comparison_rows"]:,}'
            )

        print("\nHEADER LENGTH DATA QUALITY")

        for feature, stats in feature_stats.items():
            print(f"\n{feature}")
            print("Rows:", f'{stats["rows"]:,}')
            print("Negative values:", f'{stats["negative_values"]:,}')
            print("Missing values:", f'{stats["missing_values"]:,}')
            print("Minimum:", stats["minimum"])
            print("Maximum:", stats["maximum"])

        print("\nLABEL DISTRIBUTION")

        if label_counts:
            for label, count in label_counts.items():
                print(f"{label}: {count:,}")
        else:
            print("Label column not found.")

        all_results.append({
            "file": filename,
            "total_records": total_rows,
            "pair_results": {
                f"{a} <> {b}": stats
                for (a, b), stats in pair_stats.items()
            },
            "header_length_results": feature_stats,
            "label_distribution": label_counts,
        })

    except Exception as error:
        print("ERROR:", repr(error))

# Save machine-readable results.
output_file = OUTPUT_DIR / "original_source_feature_audit.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=4)

print("\n" + "=" * 95)
print("ORIGINAL SOURCE FEATURE AUDIT COMPLETED")
print("Results saved to:", output_file)
print("No source data or model files were modified.")
print("=" * 95)
