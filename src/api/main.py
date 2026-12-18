from pathlib import Path

import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException

from src.monitoring.prediction_logger import log_prediction

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
LOG_PATH = ROOT / "reports/monitoring/prediction_logs.jsonl"

MODEL_VERSION = "forge-rf-v1"
THRESHOLD = 0.23

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

app = FastAPI(
    title="FORGE Predictive Maintenance API",
    description="Machine failure prediction and monitoring service.",
    version="1.0.0"
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": MODEL_VERSION
    }


@app.post("/predict")
def predict(payload: dict):
    if set(payload.keys()) != set(FEATURES):
        raise HTTPException(
            status_code=422,
            detail=f"Required features: {FEATURES}"
        )

    if payload["Type"] not in ["L", "M", "H"]:
        raise HTTPException(status_code=422, detail="Invalid machine Type")

    try:
        features = {
            key: float(payload[key])
            for key in FEATURES if key != "Type"
        }
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail="Numeric features must be valid numbers")

    if not all(np.isfinite(value) for value in features.values()):
        raise HTTPException(status_code=422, detail="Features must be finite")

    input_data = {**features, "Type": payload["Type"]}
    dataframe = pd.DataFrame([input_data], columns=FEATURES)

    transformed = preprocessor.transform(dataframe)
    probability = float(model.predict_proba(transformed)[0][1])
    prediction = int(probability >= THRESHOLD)

    log_record = log_prediction(
        input_features=input_data,
        probability=probability,
        threshold=THRESHOLD,
        model_version=MODEL_VERSION,
        log_path=LOG_PATH
    )

    return {
        "prediction_id": log_record["prediction_id"],
        "prediction": prediction,
        "failure_probability": probability,
        "threshold": THRESHOLD,
        "model_version": MODEL_VERSION
    }
