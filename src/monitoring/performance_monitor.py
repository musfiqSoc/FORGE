import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PREDICTION_PATH = Path("reports/monitoring/prediction_logs.jsonl")
OUTCOME_PATH = Path("reports/monitoring/outcome_logs.jsonl")
OUTPUT_PATH = Path("reports/monitoring/performance_report.json")


def load_jsonl(path):
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def run_performance_monitoring():
    predictions = load_jsonl(PREDICTION_PATH)
    outcomes = load_jsonl(OUTCOME_PATH)

    if not predictions or not outcomes:
        raise ValueError("Prediction logs and outcome logs are both required")

    prediction_df = pd.DataFrame(predictions)
    outcome_df = pd.DataFrame(outcomes)

    if prediction_df["prediction_id"].duplicated().any():
        raise ValueError("Duplicate prediction IDs found")

    if outcome_df["prediction_id"].duplicated().any():
        raise ValueError("Duplicate outcome IDs found")

    merged = prediction_df.merge(
        outcome_df,
        on="prediction_id",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise ValueError("No matched prediction outcomes found")

    y_true = merged["actual_failure"].astype(int)
    y_pred = merged["prediction"].astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    report = {
        "evaluated_records": len(merged),
        "unmatched_predictions": len(prediction_df) - len(merged),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        }
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    return report


if __name__ == "__main__":
    run_performance_monitoring()
