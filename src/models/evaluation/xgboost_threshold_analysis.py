from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]

model = joblib.load(ROOT / "artifacts/models/xgboost_baseline.joblib")
preprocessor = joblib.load(ROOT / "artifacts/preprocessors/tree_preprocessor.joblib")

target = "Machine failure"

validation = pd.read_csv(
    ROOT / "data/processed/splits/validation.csv"
)

X = validation.drop(columns=[target])
y = validation[target].astype(int)

X_processed = preprocessor.transform(X)
probabilities = model.predict_proba(X_processed)[:, 1]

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
        "TN": int(tn),
    })

df = pd.DataFrame(results)

output = ROOT / "reports/experiments/xgboost_threshold_analysis.csv"
df.to_csv(output, index=False)

print("===== TOP 10 THRESHOLDS BY F1 =====")
print(
    df.sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n===== THRESHOLDS WITH RECALL >= 0.50 =====")
print(
    df[df["recall"] >= 0.50]
    .sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    )
    .head(10).to_string(index=False)
)

print("\nREPORT SAVED:", output)
