from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

MODEL = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
VALIDATION = ROOT / "data/processed/splits/validation.csv"
CONFIG = ROOT / "configs/feature_config.json"
OUTPUT = ROOT / "reports/robustness"

with open(CONFIG, encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]
target = "Machine failure"
threshold = 0.23

df = pd.read_csv(VALIDATION)
model = joblib.load(MODEL)
preprocessor = joblib.load(PREPROCESSOR)

X = df[features]
y = df[target].to_numpy()

X_processed = preprocessor.transform(X)
probabilities = model.predict_proba(X_processed)[:, 1]
predictions = (probabilities >= threshold).astype(int)

if not np.isfinite(probabilities).all():
    raise ValueError("Invalid probability values.")

baseline = pd.DataFrame({
    "record_index": np.arange(len(df)),
    "actual": y,
    "baseline_probability": probabilities,
    "baseline_prediction": predictions
})

OUTPUT.mkdir(parents=True, exist_ok=True)
baseline.to_csv(OUTPUT / "baseline_predictions.csv", index=False)

summary = {
    "model": "Random Forest",
    "split": "validation",
    "threshold": threshold,
    "records": int(len(df)),
    "actual_failures": int(y.sum()),
    "predicted_failures": int(predictions.sum()),
    "baseline_recall": float((predictions[y == 1] == 1).mean()),
    "mean_probability": float(probabilities.mean()),
    "minimum_probability": float(probabilities.min()),
    "maximum_probability": float(probabilities.max()),
    "unique_probability_values": int(np.unique(probabilities).size)
}

with open(OUTPUT / "baseline_stability_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("===== FORGE BASELINE STABILITY AUDIT =====")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSaved: reports/robustness/baseline_predictions.csv")
print("Saved: reports/robustness/baseline_stability_summary.json")
print("STATUS: PASS")
