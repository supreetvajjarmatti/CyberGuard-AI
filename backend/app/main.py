
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)

from backend.app.services.prediction import predictor


# ==========================================
# FastAPI Application
# ==========================================

app = FastAPI(
    title="CyberGuard-AI API",
    description="AI-Based Network Intrusion Detection System",
    version="1.0.0"
)


# ==========================================
# CORS Configuration
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://10.30.94.53:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# Home Endpoint
# ==========================================

@app.get("/")
def home():
    return {
        "project": "CyberGuard-AI",
        "status": "Running",
        "message": "Network Intrusion Detection API is active."
    }


# ==========================================
# Health Check Endpoint
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "XGBoost",
        "features": len(predictor.feature_names)
    }


# ==========================================
# Single Prediction Endpoint
# ==========================================

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        result = predictor.predict(request.features)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ==========================================
# Batch Prediction Endpoint
# ==========================================

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
def predict_batch(request: BatchPredictionRequest):
    try:
        # Get the first record for debugging
        first_record = request.records[0] if request.records else {}

        print("\n========== CYBERGUARD BATCH DEBUG ==========")

        print("Records received:", len(request.records))
        print("First record type:", type(first_record))

        if isinstance(first_record, dict):

            incoming_keys = set(first_record.keys())
            expected_keys = set(predictor.feature_names)

            missing_features = sorted(expected_keys - incoming_keys)
            unexpected_features = sorted(incoming_keys - expected_keys)

            print("Incoming feature count:", len(first_record))
            print("Incoming feature names:")
            print([repr(key) for key in first_record.keys()])

            print("Expected feature count:", len(expected_keys))

            print("Missing features:", [
                repr(key) for key in missing_features
            ])

            print("Unexpected features:", [
                repr(key) for key in unexpected_features
            ])

        else:
            print("ERROR: First record is not a dictionary.")
            print("Received value:", repr(first_record)[:500])

        print("============================================\n")

        # Perform batch prediction
        result = predictor.predict_batch(request.records)

        print("Batch prediction completed successfully.")
        print("Total records:", result["total_records"])
        print("BENIGN records:", result["benign_count"])
        print("ATTACK records:", result["attack_count"])

        return result

    except ValueError as error:
        print("BATCH VALIDATION ERROR:", str(error))

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print("BATCH SERVER ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
