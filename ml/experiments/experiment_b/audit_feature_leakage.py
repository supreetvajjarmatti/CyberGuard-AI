
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.metrics import roc_auc_score

# ============================================================
# CYBERGUARD-AI: EXPERIMENT B FEATURE LEAKAGE AUDIT
# Uses training data only. Does not modify any model or dataset.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "train_final.csv.gz"
RESULTS_DIR = BASE_DIR / "results_final"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("\nCYBERGUARD-AI: FEATURE LEAKAGE AUDIT")
print("=" * 85)

# ------------------------------------------------------------
# 1. Load training dataset only
# ------------------------------------------------------------

df = pd.read_csv(DATA_FILE)

print("\nDATASET INFORMATION")
print("-" * 85)
print("Training records:", len(df))
print("Total columns:", len(df.columns))

if "Target" not in df.columns:
    raise ValueError("Target column is missing.")

if "Label" not in df.columns:
    raise ValueError("Label column is missing.")

# Only input features are considered here.
feature_columns = [
    col for col in df.columns
    if col not in ["Target", "Label"]
]

print("Input features:", len(feature_columns))

if len(feature_columns) != 78:
    raise ValueError(
        f"Expected 78 features, found {len(feature_columns)}"
    )

X = df[feature_columns].copy()
y = df["Target"].astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

print("\nTarget distribution:")
print(y.value_counts().sort_index())

# ------------------------------------------------------------
# 2. Check feature data quality
# ------------------------------------------------------------

print("\nFEATURE DATA QUALITY")
print("-" * 85)

quality_results = []

for col in feature_columns:
    values = pd.to_numeric(X[col], errors="coerce")
    finite_values = values.replace([np.inf, -np.inf], np.nan)

    quality_results.append({
        "feature": col,
        "data_type": str(X[col].dtype),
        "missing_values": int(finite_values.isna().sum()),
        "infinite_values": int(np.isinf(
            values.to_numpy(dtype=float, na_value=np.nan)
        ).sum()),
        "unique_values": int(finite_values.nunique()),
        "unique_ratio": float(
            finite_values.nunique() / len(finite_values)
        ),
        "constant_feature": bool(finite_values.nunique() <= 1)
    })

quality_df = pd.DataFrame(quality_results)

print("Constant features:",
      int(quality_df["constant_feature"].sum()))

print("Features containing missing values:",
      int((quality_df["missing_values"] > 0).sum()))

print("Features containing infinite values:",
      int((quality_df["infinite_values"] > 0).sum()))

# ------------------------------------------------------------
# 3. Detect duplicate feature columns
# ------------------------------------------------------------

print("\nDUPLICATE FEATURE COLUMN CHECK")
print("-" * 85)

duplicate_columns = []

for i, col1 in enumerate(feature_columns):
    for col2 in feature_columns[i + 1:]:
        if X[col1].equals(X[col2]):
            duplicate_columns.append([col1, col2])

print("Duplicate feature-column pairs:", len(duplicate_columns))

for pair in duplicate_columns:
    print(pair)


# ------------------------------------------------------------
# INVESTIGATE CONSTANT AND DUPLICATE FEATURES
# ------------------------------------------------------------

print("\nCONSTANT FEATURE DETAILS")
print("-" * 85)

constant_features = quality_df[
    quality_df["constant_feature"]
]["feature"].tolist()

for col in constant_features:
    print(
        f"{col}: "
        f"{X[col].value_counts(dropna=False).head(5).to_dict()}"
    )

print("\nDUPLICATE FEATURE VALUE DETAILS")
print("-" * 85)

for col1, col2 in duplicate_columns:
    print(f"{col1} == {col2}")
# ------------------------------------------------------------
# 4. Single-feature target predictability
# ------------------------------------------------------------

print("\nSINGLE-FEATURE TARGET PREDICTABILITY")
print("-" * 85)

# Sample training rows to keep the audit computationally manageable.
sample_size = min(50000, len(X))

from sklearn.model_selection import train_test_split

audit_data, _ = train_test_split(
    df,
    train_size=sample_size,
    random_state=42,
    stratify=y
)

X_sample = audit_data[feature_columns]
y_sample = audit_data["Target"].astype(int)

feature_results = []

for col in feature_columns:
    values = pd.to_numeric(
        X_sample[col], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    median_value = values.median()

    if pd.isna(median_value):
        median_value = 0.0

    values = values.fillna(median_value)

    if values.nunique() <= 1:
        auc = np.nan
        correlation = np.nan
    else:
        try:
            auc = roc_auc_score(y_sample, values)
        except Exception:
            auc = np.nan

        correlation = values.corr(y_sample)

    # AUC below 0.5 may indicate inverse prediction.
    auc_strength = (
        max(auc, 1 - auc)
        if not pd.isna(auc)
        else np.nan
    )

    feature_results.append({
        "feature": col,
        "single_feature_auc": auc,
        "auc_strength": auc_strength,
        "target_correlation": correlation,
        "unique_values": int(values.nunique())
    })

feature_df = pd.DataFrame(feature_results)

feature_df = feature_df.sort_values(
    "auc_strength",
    ascending=False,
    na_position="last"
)

print("\nTop 20 individually predictive features:")
print(feature_df.head(20).to_string(index=False))

# ------------------------------------------------------------
# 5. Flag potentially suspicious feature names
# ------------------------------------------------------------

print("\nFEATURE NAME REVIEW")
print("-" * 85)

suspicious_terms = [
    "label",
    "target",
    "class",
    "attack",
    "category",
    "prediction",
    "is_malicious"
]

name_flags = []

for col in feature_columns:
    lower_name = col.lower()

    matched_terms = [
        term for term in suspicious_terms
        if term in lower_name
    ]

    if matched_terms:
        name_flags.append({
            "feature": col,
            "matched_terms": ", ".join(matched_terms)
        })

if name_flags:
    for item in name_flags:
        print(item)
else:
    print("No obvious target-related feature names found.")

# ------------------------------------------------------------
# 6. Flag highly predictive individual features
# ------------------------------------------------------------

print("\nHIGH SINGLE-FEATURE AUC FLAGS")
print("-" * 85)

high_auc = feature_df[
    feature_df["auc_strength"] >= 0.99
]

print("Features with AUC strength >= 0.99:", len(high_auc))

if len(high_auc) > 0:
    print(high_auc.to_string(index=False))
else:
    print("No individual feature crossed the 0.99 threshold.")

# ------------------------------------------------------------
# 7. Save audit results
# ------------------------------------------------------------

feature_report = RESULTS_DIR / "feature_leakage_audit.csv"
quality_report = RESULTS_DIR / "feature_data_quality_audit.csv"
summary_file = RESULTS_DIR / "feature_leakage_audit_summary.json"

feature_df.to_csv(feature_report, index=False)
quality_df.to_csv(quality_report, index=False)

summary = {
    "dataset": "train_final.csv.gz",
    "records_audited": int(len(df)),
    "sample_records_for_single_feature_analysis": int(sample_size),
    "input_features": int(len(feature_columns)),
    "target_distribution": {
        str(k): int(v)
        for k, v in y.value_counts().sort_index().items()
    },
    "constant_features": int(
        quality_df["constant_feature"].sum()
    ),
    "features_with_missing_values": int(
        (quality_df["missing_values"] > 0).sum()
    ),
    "features_with_infinite_values": int(
        (quality_df["infinite_values"] > 0).sum()
    ),
    "duplicate_feature_column_pairs": int(
        len(duplicate_columns)
    ),
    "features_with_auc_strength_at_least_0_99": int(
        len(high_auc)
    ),
    "suspicious_feature_names": name_flags,
    "duplicate_columns": duplicate_columns,
    "note": (
        "This is a diagnostic audit, not proof of leakage. "
        "High individual feature AUC requires investigation. "
        "No features were removed and no model was modified."
    )
}

with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\nSAVED AUDIT FILES")
print("-" * 85)
print(feature_report)
print(quality_report)
print(summary_file)

print("\nFEATURE LEAKAGE AUDIT COMPLETED.")
print("No model or dataset was modified.")
print("=" * 85)
