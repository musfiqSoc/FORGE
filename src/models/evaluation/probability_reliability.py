from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
VALID_PATH = ROOT / "data/processed/splits/validation.csv"
CONFIG_PATH = ROOT / "configs/feature_config.json"

OUTPUT_DIR = ROOT / "reports/calibration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]

df = pd.read_csv(VALID_PATH)

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

X = df[features]
y_true = df["Machine failure"].to_numpy()

X_processed = preprocessor.transform(X)
probabilities = model.predict_proba(X_processed)[:, 1]

if not np.isfinite(probabilities).all():
    raise ValueError("Non-finite probability values detected.")

if ((probabilities < 0) | (probabilities > 1)).any():
    raise ValueError("Probability outside [0, 1].")

metrics = {
    "model": "Random Forest",
    "evaluation_split": "validation",
    "threshold": 0.23,
    "total_records": int(len(y_true)),
    "positive_records": int(y_true.sum()),
    "negative_records": int((y_true == 0).sum()),
    "brier_score": float(brier_score_loss(y_true, probabilities)),
    "log_loss": float(log_loss(y_true, probabilities)),
    "roc_auc": float(roc_auc_score(y_true, probabilities)),
    "average_precision": float(average_precision_score(y_true, probabilities)),
    "mean_predicted_probability": float(probabilities.mean()),
    "actual_failure_rate": float(y_true.mean()),
    "minimum_probability": float(probabilities.min()),
    "maximum_probability": float(probabilities.max()),
    "median_probability": float(np.median(probabilities))
}

output = OUTPUT_DIR / "baseline_reliability_metrics.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("===== FORGE BASELINE PROBABILITY RELIABILITY =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nREPORT:", output)
print("STATUS: PASS")
