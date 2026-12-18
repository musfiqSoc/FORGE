from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
TEST_PATH = ROOT / "data/processed/splits/test.csv"
OUTPUT_PATH = ROOT / "reports/experiments/final_test_evaluation.json"

TARGET = "Machine failure"
THRESHOLD = 0.23

# Load saved model and fitted preprocessor.
# Do not fit or retrain anything during final evaluation.
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

df = pd.read_csv(TEST_PATH)

if TARGET not in df.columns:
    raise ValueError(f"Target column missing: {TARGET}")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

if len(df) != 1500:
    raise ValueError(f"Unexpected test record count: {len(df)}")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Unexpected target values detected.")

X_processed = preprocessor.transform(X)

if not np.isfinite(X_processed).all():
    raise ValueError("Non-finite values found after preprocessing.")

probabilities = model.predict_proba(X_processed)[:, 1]
predictions = (probabilities >= THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y, predictions, labels=[0, 1]
).ravel()

report = {
    "project": "FORGE",
    "evaluation": "final_test",
    "model": "Random Forest",
    "experiment": "default",
    "split": "test",
    "threshold": THRESHOLD,
    "test_records": int(len(y)),
    "positive_test_records": int(y.sum()),
    "negative_test_records": int((y == 0).sum()),
    "average_precision": float(average_precision_score(y, probabilities)),
    "precision": float(precision_score(y, predictions, zero_division=0)),
    "recall": float(recall_score(y, predictions, zero_division=0)),
    "f1": float(f1_score(y, predictions, zero_division=0)),
    "roc_auc": float(roc_auc_score(y, probabilities)),
    "confusion_matrix": [
        [int(tn), int(fp)],
        [int(fn), int(tp)],
    ],
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),
    "test_used_for_training": False,
    "threshold_tuned_on_test": False,
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("===== FORGE FINAL TEST EVALUATION =====")
print("Model:", report["model"])
print("Threshold:", THRESHOLD)
print("Test records:", len(y))
print("Positive test records:", int(y.sum()))
print("Negative test records:", int((y == 0).sum()))

print("\n===== FINAL METRICS =====")
for metric in [
    "average_precision",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]:
    print(f"{metric}: {report[metric]:.6f}")

print("\n===== CONFUSION MATRIX =====")
print("TN:", tn, "| FP:", fp)
print("FN:", fn, "| TP:", tp)

print("\nREPORT SAVED:", OUTPUT_PATH)
