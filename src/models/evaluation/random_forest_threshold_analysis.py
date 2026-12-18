from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]

VALID_PATH = ROOT / "data/processed/splits/validation.csv"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
OUTPUT_PATH = ROOT / "reports/experiments/random_forest_threshold_analysis.csv"

TARGET = "Machine failure"

# Load validation data and fitted artifacts
valid_df = pd.read_csv(VALID_PATH)

X_valid = valid_df.drop(columns=[TARGET])
y_valid = valid_df[TARGET]

preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

X_valid_processed = preprocessor.transform(X_valid)

# Calculate probabilities once
y_prob = model.predict_proba(X_valid_processed)[:, 1]

results = []

for threshold in np.arange(0.01, 1.00, 0.01):
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_valid, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y_valid, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_valid, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_valid, y_pred, zero_division=0
        ),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    })

df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("===== TOP 10 THRESHOLDS BY F1 =====")
print(
    df.sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n===== THRESHOLDS WITH RECALL >= 50% =====")

candidates = df[df["recall"] >= 0.50]

if candidates.empty:
    print("No qualifying threshold.")
else:
    print(
        candidates.sort_values(
            ["f1", "precision"],
            ascending=False
        ).head(10).to_string(index=False)
    )

print("\nSAVED:", OUTPUT_PATH)
