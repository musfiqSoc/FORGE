from pathlib import Path
import json
import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]

TREE_PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"

TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALIDATION_PATH = ROOT / "data/processed/splits/validation.csv"

MODEL_PATH = ROOT / "artifacts/models/xgboost_weighted.joblib"
REPORT_PATH = ROOT / "reports/experiments/xgboost_weighted.json"

TARGET = "Machine failure"
THRESHOLD = 0.50
SCALE_POS_WEIGHT = 6763 / 237

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET].astype(int)

X_validation = validation_df.drop(columns=[TARGET])
y_validation = validation_df[TARGET].astype(int)

preprocessor = joblib.load(TREE_PREPROCESSOR_PATH)

X_train_processed = preprocessor.transform(X_train)
X_validation_processed = preprocessor.transform(X_validation)

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=SCALE_POS_WEIGHT,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)

print("=" * 60)
print("FORGE - WEIGHTED XGBOOST")
print("=" * 60)
print("Training records:", len(X_train))
print("Positive records:", int(y_train.sum()))
print("Negative records:", int((y_train == 0).sum()))
print("Scale pos weight:", SCALE_POS_WEIGHT)

print("\nTraining Weighted XGBoost...")
model.fit(X_train_processed, y_train)

probabilities = model.predict_proba(X_validation_processed)[:, 1]
predictions = (probabilities >= THRESHOLD).astype(int)

cm = confusion_matrix(
    y_validation, predictions, labels=[0, 1]
)

results = {
    "model": "XGBoost",
    "experiment": "class_imbalance_weighted",
    "split": "validation",
    "threshold": THRESHOLD,
    "average_precision": float(
        average_precision_score(y_validation, probabilities)
    ),
    "precision": float(
        precision_score(y_validation, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_validation, predictions, zero_division=0)
    ),
    "f1": float(
        f1_score(y_validation, predictions, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_validation, probabilities)
    ),
    "confusion_matrix": cm.tolist(),
    "true_negative": int(cm[0, 0]),
    "false_positive": int(cm[0, 1]),
    "false_negative": int(cm[1, 0]),
    "true_positive": int(cm[1, 1]),
    "training_parameters": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": SCALE_POS_WEIGHT,
        "random_state": 42,
        "tree_method": "hist",
    },
}

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\n===== WEIGHTED XGBOOST RESULTS =====")

for key, value in results.items():
    print(f"{key}: {value}")

print("\nMODEL SAVED:", MODEL_PATH)
print("REPORT SAVED:", REPORT_PATH)
print("\nWEIGHTED XGBOOST TRAINING COMPLETE")
