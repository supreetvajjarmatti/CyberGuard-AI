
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

        if 1 not in list(self.model.classes_):
            raise ValueError(
                "The loaded model does not contain the ATTACK class (1)."
            )

        print("CyberGuard-AI model loaded successfully.")
        print(f"Features expected: {len(self.feature_names)}")

    # Validate one input record.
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

    # Prepare and validate batch data.
    def _prepare_dataframe(self, records):

        if not records:
            raise ValueError(
                "No records provided for prediction."
            )

        rows = []

        for index, input_features in enumerate(records):

            try:
                rows.append(
                    self._validate_features(input_features)
                )

            except ValueError as error:
                raise ValueError(
                    f"Record {index + 1}: {error}"
                )

        data = pd.DataFrame(
            rows,
            columns=self.feature_names
        )

        return data

    # Format individual prediction.
    def _format_prediction(self, prediction, probabilities):

        prediction = int(prediction)

        classes = list(self.model.classes_)
        class_index = classes.index(prediction)

        confidence = float(
            probabilities[class_index]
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

    # Batch prediction with ALL individual attack details.
    def predict_batch(self, records):

        data = self._prepare_dataframe(records)

        predictions = self.model.predict(data)
        probabilities = self.model.predict_proba(data)

        benign_count = int(np.sum(predictions == 0))
        attack_count = int(np.sum(predictions == 1))

        classes = list(self.model.classes_)
        attack_class_index = classes.index(1)

        attack_records = []

        for index, prediction in enumerate(predictions):

            if int(prediction) != 1:
                continue

            confidence = round(
                float(
                    probabilities[index][attack_class_index]
                ) * 100,
                2
            )

            if confidence >= 90:
                risk_level = "HIGH"
            elif confidence >= 70:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"

            attack_records.append({
                "record_number": index + 1,
                "prediction": "ATTACK",
                "target": 1,
                "confidence": confidence,
                "risk_level": risk_level,
                "features": {
                    key: float(value)
                    for key, value in
                    data.iloc[index].to_dict().items()
                }
            })

        return {
            "total_records": len(predictions),
            "benign_count": benign_count,
            "attack_count": attack_count,
            "attack_records": attack_records,
            "attack_details_truncated": False
        }


# Load model once when the API starts.
predictor = CyberGuardPredictor()
