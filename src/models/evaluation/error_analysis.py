from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
VALID_PATH = ROOT / "data/processed/splits/validation.csv"
CONFIG_PATH = ROOT / "configs/feature_config.json"
OUTPUT_DIR = ROOT / "reports/error_analysis"

THRESHOLD = 0.23
TARGET = "Machine failure"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]

df = pd.read_csv(VALID_PATH)

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

X = df[features]
y_true = df[TARGET].to_numpy()

X_processed = preprocessor.transform(X)
probabilities = model.predict_proba(X_processed)[:, 1]
y_pred = (probabilities >= THRESHOLD).astype(int)

results = df[features].copy()
results["actual"] = y_true
results["predicted"] = y_pred
results["failure_probability"] = probabilities

results["error_type"] = np.select(
    [
        (y_true == 1) & (y_pred == 0),
        (y_true == 0) & (y_pred == 1)
    ],
    [
        "False Negative",
        "False Positive"
    ],
    default="Correct"
)

fn = results[results["error_type"] == "False Negative"].copy()
fp = results[results["error_type"] == "False Positive"].copy()

fn.to_csv(OUTPUT_DIR / "false_negatives.csv", index=False)
fp.to_csv(OUTPUT_DIR / "false_positives.csv", index=False)

summary = {
    "evaluation_split": "validation",
    "threshold": THRESHOLD,
    "total_records": int(len(results)),
    "false_negatives": int(len(fn)),
    "false_positives": int(len(fp)),
    "true_positives": int(((y_true == 1) & (y_pred == 1)).sum()),
    "true_negatives": int(((y_true == 0) & (y_pred == 0)).sum())
}

with open(OUTPUT_DIR / "error_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("===== FORGE ERROR ANALYSIS =====")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\n===== FALSE NEGATIVE CASES =====")
print(fn.to_string(index=False))

print("\n===== FALSE POSITIVE COUNT =====")
print(len(fp))

print("\nREPORTS:", OUTPUT_DIR)
print("STATUS: PASS")
