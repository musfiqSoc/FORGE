from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "experiments"

models = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]

rows = []

for model_name in models:
    report_path = REPORT_DIR / f"{model_name}_baseline.json"

    with open(report_path, "r", encoding="utf-8-sig") as file:
        report = json.load(file)

    cm = report["confusion_matrix"]

    rows.append({
        "model": report["model"],
        "split": report.get("split", "validation"),
        "threshold": report["threshold"],
        "PR_AUC": report["average_precision"],
        "Precision": report["precision"],
        "Recall": report["recall"],
        "F1": report["f1"],
        "ROC_AUC": report["roc_auc"],
        "TN": cm[0][0],
        "FP": cm[0][1],
        "FN": cm[1][0],
        "TP": cm[1][1],
    })

df = pd.DataFrame(rows)

df = df.sort_values(
    ["PR_AUC", "F1"],
    ascending=False
)

output_csv = REPORT_DIR / "baseline_model_comparison.csv"
output_json = REPORT_DIR / "baseline_model_comparison.json"

df.to_csv(output_csv, index=False)
df.to_json(output_json, orient="records", indent=4)

print("===== BASELINE MODEL COMPARISON =====")
print(df.to_string(index=False))

print("\n===== RANKING BY PR-AUC =====")
for rank, model in enumerate(df["model"], start=1):
    print(f"{rank}. {model}")

print("\nCSV SAVED:", output_csv)
print("JSON SAVED:", output_json)
