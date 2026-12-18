from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALID_PATH = ROOT / "data/processed/splits/validation.csv"

PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
MODEL_PATH = ROOT / "artifacts/models/random_forest_weighted.joblib"
REPORT_PATH = ROOT / "reports/experiments/random_forest_weighted.json"

TARGET = "Machine failure"
THRESHOLD = 0.50

print("=" * 60)
print("FORGE - WEIGHTED RANDOM FOREST")
print("=" * 60)

train_df = pd.read_csv(TRAIN_PATH)
valid_df = pd.read_csv(VALID_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_valid = valid_df.drop(columns=[TARGET])
y_valid = valid_df[TARGET]

print(f"Train records: {len(X_train)}")
print(f"Validation records: {len(X_valid)}")

preprocessor = joblib.load(PREPROCESSOR_PATH)

X_train_processed = preprocessor.transform(X_train)
X_valid_processed = preprocessor.transform(X_valid)

print(f"Processed train shape: {X_train_processed.shape}")
print(f"Processed validation shape: {X_valid_processed.shape}")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

print("\nTraining Weighted Random Forest...")
model.fit(X_train_processed, y_train)

y_prob = model.predict_proba(X_valid_processed)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)

metrics = {
    "model": "RandomForestClassifier",
    "experiment": "class_weight_balanced",
    "threshold": THRESHOLD,
    "average_precision": float(average_precision_score(y_valid, y_prob)),
    "precision": float(precision_score(y_valid, y_pred, zero_division=0)),
    "recall": float(recall_score(y_valid, y_pred, zero_division=0)),
    "f1": float(f1_score(y_valid, y_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_valid, y_prob)),
    "confusion_matrix": confusion_matrix(y_valid, y_pred).tolist(),
    "train_records": int(len(X_train)),
    "validation_records": int(len(X_valid)),
    "positive_validation_records": int(y_valid.sum()),
    "class_weight": "balanced",
    "random_state": 42,
    "n_estimators": 200,
}

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\n===== WEIGHTED RANDOM FOREST RESULTS =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nMODEL SAVED:", MODEL_PATH)
print("REPORT SAVED:", REPORT_PATH)
print("\nWEIGHTED RANDOM FOREST TRAINING COMPLETE")
