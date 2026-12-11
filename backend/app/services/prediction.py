
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = PROJECT_ROOT / "ml" / "models"

MODEL_PATH = MODEL_DIR / "xgboost_model.joblib"
FEATURE_PATH = MODEL_DIR / "feature_names.joblib"


class CyberGuardPredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        if not FEATURE_PATH.exists():
            raise FileNotFoundError(
                f"Feature names not found: {FEATURE_PATH}"
            )

        self.model = joblib.load(MODEL_PATH)
        self.feature_names = list(joblib.load(FEATURE_PATH))

        if len(self.feature_names) != 78:
            raise ValueError(
                f"Expected 78 model features, found {len(self.feature_names)}."
            )

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError(
                "Duplicate feature names found in the model feature list."
            )

        print("CyberGuard-AI model loaded successfully.")
        print(f"Features expected: {len(self.feature_names)}")

    # Validate input feature names and values.
    def _validate_features(self, input_features):

        if not isinstance(input_features, dict):
            raise ValueError(
                "Each record must contain a dictionary of features."
            )

        input_names = set(input_features.keys())
        expected_names = set(self.feature_names)

        missing_features = expected_names - input_names
        unexpected_features = input_names - expected_names

        if missing_features:
            raise ValueError(
                "Missing required features: "
                + ", ".join(sorted(missing_features))
            )

        if unexpected_features:
            raise ValueError(
                "Unexpected features found: "
                + ", ".join(sorted(unexpected_features))
            )

        row = {}

        for feature in self.feature_names:

            value = input_features[feature]

            if value is None:
                raise ValueError(
                    f"Missing value for feature: {feature}"
                )

            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Feature '{feature}' must contain a numeric value."
                )

            if not np.isfinite(number):
                raise ValueError(
                    f"Feature '{feature}' contains a non-finite value."
                )

            row[feature] = number

        return row

    # Prepare and validate the complete input dataset.
    
    # Prepare and validate the complete input dataset efficiently.
    def _prepare_dataframe(self, records):

        if not records:
            raise ValueError(
                "No records provided for prediction."
            )

        # Construct the DataFrame directly from input records.
        data = pd.DataFrame.from_records(records)

        expected_names = set(self.feature_names)
        incoming_names = set(data.columns)

        missing_features = expected_names - incoming_names
        unexpected_features = incoming_names - expected_names

        if missing_features:
            raise ValueError(
                "Missing required features: "
                + ", ".join(sorted(missing_features))
            )

        if unexpected_features:
            raise ValueError(
                "Unexpected features found: "
                + ", ".join(sorted(unexpected_features))
            )

        # Maintain exactly the feature order used during training.
        data = data.loc[:, self.feature_names]

        # Convert feature columns to numeric values.
        try:
            data = data.apply(
                pd.to_numeric,
                errors="raise"
            )
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Input contains non-numeric feature values: {error}"
            )

        # Reject missing, infinite and invalid values.
        values = data.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "Input contains missing or non-finite feature values."
            )

        return data


        if not records:
            raise ValueError(
                "No records provided for prediction."
            )

        rows = []

        for index, input_features in enumerate(records):

            try:
                row = self._validate_features(input_features)
                rows.append(row)

            except ValueError as error:
                raise ValueError(
                    f"Record {index + 1}: {error}"
                )

        data = pd.DataFrame(
            rows,
            columns=self.feature_names
        )

        if not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError(
                "Input contains non-finite feature values."
            )

        return data

    # Format individual prediction result.
    def _format_prediction(self, prediction, probabilities):

        prediction = int(prediction)

        confidence = float(
            probabilities[prediction]
        ) * 100

        if prediction == 1:

            result = "ATTACK"

            if confidence >= 90:
                risk = "HIGH"
            elif confidence >= 70:
                risk = "MEDIUM"
            else:
                risk = "LOW"

            message = (
                "Potential malicious network traffic detected."
            )

        else:

            result = "BENIGN"
            risk = "LOW"
            message = "Network traffic appears normal."

        return {
            "prediction": result,
            "target": prediction,
            "confidence": round(confidence, 2),
            "risk_level": risk,
            "message": message
        }

    # Single-record prediction.
    def predict(self, input_features):

        data = self._prepare_dataframe(
            [input_features]
        )

        predictions = self.model.predict(data)
        probabilities = self.model.predict_proba(data)

        return self._format_prediction(
            predictions[0],
            probabilities[0]
        )

    # Batch prediction - summary only.
    def predict_batch(self, records):

        data = self._prepare_dataframe(records)

        predictions = self.model.predict(data)

        benign_count = int(np.sum(predictions == 0))
        attack_count = int(np.sum(predictions == 1))

        return {
            "total_records": len(predictions),
            "benign_count": benign_count,
            "attack_count": attack_count
        }


# Load model once when the API starts.
predictor = CyberGuardPredictor()
