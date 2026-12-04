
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
        self.feature_names = joblib.load(FEATURE_PATH)

        print("CyberGuard-AI model loaded successfully.")
        print(f"Features expected: {len(self.feature_names)}")

    def _prepare_dataframe(self, records):

        if not records:
            raise ValueError(
                "No records provided for prediction."
            )

        rows = []

        for input_features in records:

            row = {}

            # Maintain the exact feature order used during training.
            for feature in self.feature_names:
                row[feature] = input_features.get(feature, 0.0)

            rows.append(row)

        data = pd.DataFrame(
            rows,
            columns=self.feature_names
        )

        data = data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        if data.isnull().values.any():
            raise ValueError(
                "Input contains missing or invalid feature values."
            )

        if not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError(
                "Input contains non-finite values."
            )

        return data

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

    def predict_batch(self, records):

        data = self._prepare_dataframe(records)

        predictions = self.model.predict(data)
        probabilities = self.model.predict_proba(data)

        results = []

        for prediction, probability in zip(
            predictions,
            probabilities
        ):

            result = self._format_prediction(
                prediction,
                probability
            )

            results.append(result)

        benign_count = sum(
            1 for result in results
            if result["target"] == 0
        )

        attack_count = sum(
            1 for result in results
            if result["target"] == 1
        )

        return {
            "total_records": len(results),
            "benign_count": benign_count,
            "attack_count": attack_count,
            "predictions": results
        }


# Load model once when the API starts.
predictor = CyberGuardPredictor()
