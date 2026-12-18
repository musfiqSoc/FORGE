from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[3]

config = json.loads(
    (ROOT / "configs/experiment_config.json").read_text(encoding="utf-8-sig")
)

model = joblib.load(
    ROOT / "artifacts/models/logistic_regression_baseline.joblib"
)

preprocessor = joblib.load(
    ROOT / "artifacts/preprocessors/logistic_preprocessor.joblib"
)

df = pd.read_csv(ROOT / "data/processed/splits/validation.csv")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]

X = preprocessor.transform(df[features])
y = df[config["target_column"]]

probabilities = model.predict_proba(X)[:, 1]

results = []

for threshold in np.arange(0.01, 1.00, 0.01):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn)
    })

report = pd.DataFrame(results)

output = ROOT / "reports/experiments/logistic_threshold_analysis.csv"
report.to_csv(output, index=False)

print("===== THRESHOLD ANALYSIS =====")
print(report.iloc[::5].to_string(index=False))
print("\nFull report saved:", output)
