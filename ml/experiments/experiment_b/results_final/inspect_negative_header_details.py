from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "ml" / "data" / "processed"

FILES = [
    "Monday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Tuesday-WorkingHours.pcap_ISCX_cleaned.csv",
    "Wednesday-workingHours.pcap_ISCX_cleaned.csv",
]

HEADER = "Fwd Header Length"

def main():
    total = 0

    for filename in FILES:
        path = DATA_DIR / filename
        print("\n" + "=" * 85)
        print("FILE:", filename)
        print("=" * 85)

        file_count = 0

        for chunk_number, chunk in enumerate(
            pd.read_csv(path, chunksize=100_000, low_memory=False),
            start=1
        ):
            values = pd.to_numeric(chunk[HEADER], errors="coerce")
            bad = chunk.loc[values < 0].copy()

            if bad.empty:
                continue

            file_count += len(bad)
            total += len(bad)

            bad.insert(
                0,
                "Source chunk number",
                chunk_number
            )

            bad.insert(
                1,
                "Row within chunk",
                bad.index
            )

            preferred = [
                "Source chunk number",
                "Row within chunk",
                "Flow ID",
                "Source IP",
                "Source Port",
                "Destination IP",
                "Destination Port",
                "Protocol",
                "Timestamp",
                "Flow Duration",
                "Total Fwd Packets",
                "Total Backward Packets",
                "Fwd Header Length",
                "Fwd Header Length.1",
                "Label",
            ]

            columns = [c for c in preferred if c in bad.columns]

            print(bad[columns].to_string(index=False))

        print("Negative records in this file:", file_count)

    print("\nTOTAL NEGATIVE RECORDS:", total)


if __name__ == "__main__":
    main()