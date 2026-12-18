from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[3]

model = joblib.load(
    ROOT / "artifacts/models/logistic_regression_weighted.joblib"
)

preprocessor = joblib.load(
    ROOT / "artifacts/preprocessors/logistic_preprocessor.joblib"
)

df = pd.read_csv(
    ROOT / "data/processed/splits/validation.csv"
)

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]

X = preprocessor.transform(df[features])
y = df["Machine failure"]

probabilities = model.predict_proba(X)[:, 1]

rows = []

for threshold in [i / 100 for i in range(1, 100)]:
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    rows.append({
        "threshold": threshold,
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

result = pd.DataFrame(rows)

output = ROOT / "reports/experiments/logistic_weighted_threshold_analysis.csv"
result.to_csv(output, index=False)

print("===== TOP 10 WEIGHTED LR THRESHOLDS BY F1 =====")
print(
    result.sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n===== THRESHOLDS WITH RECALL >= 0.50 =====")
print(
    result[result["recall"] >= 0.50]
    .sort_values(
        ["f1", "precision"],
        ascending=False
    )
    .head(10)
    .to_string(index=False)
)

print("\nCSV SAVED:", output)
