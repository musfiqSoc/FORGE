from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[3]

config = json.loads(
    (ROOT / "configs/experiment_config.json").read_text(
        encoding="utf-8-sig"
    )
)

preprocessor = joblib.load(
    ROOT / "artifacts/preprocessors/logistic_preprocessor.joblib"
)

splits = {}

for split_name in ["train", "validation"]:
    df = pd.read_csv(
        ROOT / f"data/processed/splits/{split_name}.csv"
    )

    features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type"
    ]

    X = df[features]
    y = df[config["target_column"]]

    X_transformed = preprocessor.transform(X)
    splits[split_name] = (X_transformed, y)

model_config = config["models"]["logistic_regression"]

model = LogisticRegression(
    class_weight="balanced",
    max_iter=model_config["max_iter"],
    random_state=model_config["random_state"]
)

X_train, y_train = splits["train"]
X_valid, y_valid = splits["validation"]

print("Training Logistic Regression with class_weight='balanced'...")
model.fit(X_train, y_train)

valid_probabilities = model.predict_proba(X_valid)[:, 1]

threshold = config["evaluation"]["threshold_default"]
valid_predictions = (
    valid_probabilities >= threshold
).astype(int)

metrics = {
    "model": "Logistic Regression",
    "experiment": "class_weight_balanced",
    "class_weight": "balanced",
    "split": "validation",
    "threshold": threshold,
    "average_precision": average_precision_score(
        y_valid, valid_probabilities
    ),
    "precision": precision_score(
        y_valid, valid_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_valid, valid_predictions, zero_division=0
    ),
    "f1": f1_score(
        y_valid, valid_predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(
        y_valid, valid_probabilities
    ),
    "confusion_matrix": confusion_matrix(
        y_valid, valid_predictions
    ).tolist()
}

artifact_dir = ROOT / "artifacts/models"
report_dir = ROOT / "reports/experiments"

artifact_dir.mkdir(parents=True, exist_ok=True)
report_dir.mkdir(parents=True, exist_ok=True)

model_path = artifact_dir / "logistic_regression_weighted.joblib"
report_path = report_dir / "logistic_regression_weighted.json"

joblib.dump(model, model_path)

report_path.write_text(
    json.dumps(metrics, indent=4),
    encoding="utf-8"
)

print("\n===== LOGISTIC REGRESSION CLASS-WEIGHTED =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nModel saved:", model_path)
print("Report saved:", report_path)
