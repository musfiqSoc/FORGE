from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports/experiments"

EXPERIMENTS = [
    {
        "model": "Logistic Regression",
        "experiment": "Default",
        "report": "logistic_regression_baseline.json",
        "thresholds": "logistic_threshold_analysis.csv",
    },
    {
        "model": "Logistic Regression",
        "experiment": "Weighted",
        "report": "logistic_regression_weighted.json",
        "thresholds": "logistic_weighted_threshold_analysis.csv",
    },
    {
        "model": "Random Forest",
        "experiment": "Default",
        "report": "random_forest_baseline.json",
        "thresholds": "random_forest_threshold_analysis.csv",
    },
    {
        "model": "Random Forest",
        "experiment": "Weighted",
        "report": "random_forest_weighted.json",
        "thresholds": "random_forest_weighted_threshold_analysis.csv",
    },
    {
        "model": "XGBoost",
        "experiment": "Default",
        "report": "xgboost_baseline.json",
        "thresholds": "xgboost_threshold_analysis.csv",
    },
    {
        "model": "XGBoost",
        "experiment": "Weighted",
        "report": "xgboost_weighted.json",
        "thresholds": "xgboost_weighted_threshold_analysis.csv",
    },
]

rows = []

for item in EXPERIMENTS:
    with open(REPORT_DIR / item["report"], "r", encoding="utf-8-sig") as f:
        report = json.load(f)

    threshold_df = pd.read_csv(REPORT_DIR / item["thresholds"])

    best = (
        threshold_df
        .sort_values(
            ["f1", "recall", "precision"],
            ascending=False
        )
        .iloc[0]
    )

    cm = report["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    rows.append({
        "model": item["model"],
        "experiment": item["experiment"],

        "pr_auc": report["average_precision"],
        "roc_auc": report["roc_auc"],

        "default_threshold": report["threshold"],
        "default_precision": report["precision"],
        "default_recall": report["recall"],
        "default_f1": report["f1"],
        "default_TP": tp,
        "default_FP": fp,
        "default_FN": fn,
        "default_TN": tn,

        "optimized_threshold": float(best["threshold"]),
        "optimized_precision": float(best["precision"]),
        "optimized_recall": float(best["recall"]),
        "optimized_f1": float(best["f1"]),
        "optimized_TP": int(best["TP"]),
        "optimized_FP": int(best["FP"]),
        "optimized_FN": int(best["FN"]),
        "optimized_TN": int(best["TN"]),
    })

result = pd.DataFrame(rows)

result = result.sort_values(
    ["optimized_f1", "pr_auc"],
    ascending=False
).reset_index(drop=True)

csv_path = REPORT_DIR / "default_vs_weighted_comparison.csv"
json_path = REPORT_DIR / "default_vs_weighted_comparison.json"

result.to_csv(csv_path, index=False)
result.to_json(json_path, orient="records", indent=4)

print("===== DEFAULT VS WEIGHTED MODEL COMPARISON =====")
print(
    result[
        [
            "model",
            "experiment",
            "pr_auc",
            "roc_auc",
            "optimized_threshold",
            "optimized_precision",
            "optimized_recall",
            "optimized_f1",
            "optimized_FP",
            "optimized_FN",
        ]
    ].to_string(index=False)
)

print("\n===== RANKING BY OPTIMIZED F1 =====")
for index, row in result.iterrows():
    print(
        f"{index + 1}. {row['model']} ({row['experiment']})"
        f" | F1={row['optimized_f1']:.4f}"
        f" | PR-AUC={row['pr_auc']:.4f}"
    )

print("\nCSV SAVED:", csv_path)
print("JSON SAVED:", json_path)
