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

CONFIG_PATH = ROOT / "configs" / "experiment_config.json"
TREE_PREPROCESSOR_PATH = ROOT / "artifacts" / "preprocessors" / "tree_preprocessor.joblib"

TRAIN_PATH = ROOT / "data" / "processed" / "splits" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "processed" / "splits" / "validation.csv"

MODEL_PATH = ROOT / "artifacts" / "models" / "xgboost_baseline.joblib"
REPORT_PATH = ROOT / "reports" / "experiments" / "xgboost_baseline.json"

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as file:
    config = json.load(file)

model_config = config["models"]["xgboost"]

if not model_config["enabled"]:
    raise RuntimeError("XGBoost is disabled in experiment_config.json")

target = config["target_column"]
random_state = model_config["random_state"]
scale_pos_weight = model_config["scale_pos_weight"]
threshold = config["evaluation"]["threshold_default"]

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df.drop(columns=[target])
y_train = train_df[target].astype(int)

X_validation = validation_df.drop(columns=[target])
y_validation = validation_df[target].astype(int)

preprocessor = joblib.load(TREE_PREPROCESSOR_PATH)

X_train_processed = preprocessor.transform(X_train)
X_validation_processed = preprocessor.transform(X_validation)

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=random_state,
    n_jobs=-1,
    tree_method="hist",
)

print("Training XGBoost baseline...")
model.fit(X_train_processed, y_train)

probabilities = model.predict_proba(X_validation_processed)[:, 1]
predictions = (probabilities >= threshold).astype(int)

cm = confusion_matrix(y_validation, predictions, labels=[0, 1])

results = {
    "model": "XGBoost",
    "split": "validation",
    "threshold": threshold,
    "average_precision": float(
        average_precision_score(y_validation, probabilities)
    ),
    "precision": float(
        precision_score(y_validation, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_validation, predictions, zero_division=0)
    ),
    "f1": float(f1_score(y_validation, predictions, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_validation, probabilities)),
    "confusion_matrix": cm.tolist(),
    "true_negative": int(cm[0, 0]),
    "false_positive": int(cm[0, 1]),
    "false_negative": int(cm[1, 0]),
    "true_positive": int(cm[1, 1]),
    "training_parameters": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_state,
        "tree_method": "hist",
    },
}

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\n===== XGBOOST BASELINE =====")
for key, value in results.items():
    if key not in ("training_parameters",):
        print(f"{key}: {value}")

print("\nMODEL SAVED:", MODEL_PATH)
print("REPORT SAVED:", REPORT_PATH)
