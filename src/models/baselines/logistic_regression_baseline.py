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
    (ROOT / "configs/experiment_config.json").read_text(encoding="utf-8-sig")
)

preprocessor = joblib.load(
    ROOT / "artifacts/preprocessors/logistic_preprocessor.joblib"
)

splits = {}

for split_name in ["train", "validation"]:
    df = pd.read_csv(ROOT / f"data/processed/splits/{split_name}.csv")

    X = df[
        config["models"]["logistic_regression"].get(
            "features",
            [
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
                "Type"
            ]
        )
    ]

    y = df[config["target_column"]]

    X_transformed = preprocessor.transform(X)
    splits[split_name] = (X_transformed, y)

model_config = config["models"]["logistic_regression"]

model = LogisticRegression(
    class_weight=model_config["class_weight"],
    max_iter=model_config["max_iter"],
    random_state=model_config["random_state"]
)

X_train, y_train = splits["train"]
X_valid, y_valid = splits["validation"]

print("Training Logistic Regression baseline...")
model.fit(X_train, y_train)

valid_probabilities = model.predict_proba(X_valid)[:, 1]

threshold = config["evaluation"]["threshold_default"]
valid_predictions = (valid_probabilities >= threshold).astype(int)

metrics = {
    "model": "Logistic Regression",
    "experiment": "baseline",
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

joblib.dump(model, artifact_dir / "logistic_regression_baseline.joblib")

(report_dir / "logistic_regression_baseline.json").write_text(
    json.dumps(metrics, indent=4),
    encoding="utf-8"
)

print("\n===== LOGISTIC REGRESSION BASELINE =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nModel saved:", artifact_dir / "logistic_regression_baseline.joblib")
print("Report saved:", report_dir / "logistic_regression_baseline.json")
