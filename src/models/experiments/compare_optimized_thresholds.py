from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "experiments"

files = {
    "Logistic Regression": "logistic_threshold_analysis.csv",
    "Random Forest": "random_forest_threshold_analysis.csv",
    "XGBoost": "xgboost_threshold_analysis.csv",
}

rows = []

for model_name, filename in files.items():
    path = REPORT_DIR / filename
    df = pd.read_csv(path)

    # Select the threshold with the highest F1.
    best = df.sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    ).iloc[0]

    rows.append({
        "model": model_name,
        "threshold": best["threshold"],
        "precision": best["precision"],
        "recall": best["recall"],
        "f1": best["f1"],
        "TP": int(best["TP"]),
        "FP": int(best["FP"]),
        "FN": int(best["FN"]),
        "TN": int(best["TN"]),
    })

result = pd.DataFrame(rows)

result = result.sort_values(
    ["f1", "recall", "precision"],
    ascending=False
)

csv_path = REPORT_DIR / "optimized_threshold_comparison.csv"
json_path = REPORT_DIR / "optimized_threshold_comparison.json"

result.to_csv(csv_path, index=False)
result.to_json(json_path, orient="records", indent=4)

print("===== OPTIMIZED THRESHOLD COMPARISON =====")
print(result.to_string(index=False))

print("\n===== RANKING BY F1 =====")
for rank, model in enumerate(result["model"], start=1):
    print(f"{rank}. {model}")

print("\nCSV SAVED:", csv_path)
print("JSON SAVED:", json_path)
