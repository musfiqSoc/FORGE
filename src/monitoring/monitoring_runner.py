import json
from pathlib import Path

import pandas as pd

from src.monitoring.drift_detector import detect_data_drift

ROOT = Path(__file__).resolve().parents[2]

REFERENCE_PATH = ROOT / "reports/monitoring/reference_data.csv"
LOG_PATH = ROOT / "reports/monitoring/prediction_logs.jsonl"
OUTPUT_PATH = ROOT / "reports/monitoring/latest_drift_report.json"


def run_monitoring(log_path=LOG_PATH):
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError("Exact training reference not found")

    if not Path(log_path).exists():
        raise FileNotFoundError("Prediction log not found")

    reference = pd.read_csv(REFERENCE_PATH)

    records = []
    with Path(log_path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records.append(record["input_features"])

    if not records:
        raise ValueError("No prediction records available")

    current = pd.DataFrame(records)

    features = list(reference.columns)
    missing = [feature for feature in features if feature not in current.columns]

    if missing:
        raise ValueError(f"Missing monitored features: {missing}")

    current = current[features]

    results = detect_data_drift(reference, current)

    report = {
        "monitoring_timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "reference_split": "train",
        "reference_records": len(reference),
        "current_records": len(current),
        "drift_threshold": 0.20,
        "overall_drift_detected": bool(results["drift_detected"].any()),
        "feature_results": results.to_dict(orient="records"),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report


if __name__ == "__main__":
    report = run_monitoring()

    print("===== FORGE MONITORING REPORT =====")
    print("Reference records:", report["reference_records"])
    print("Current records:", report["current_records"])
    print("Overall drift:", report["overall_drift_detected"])

    for item in report["feature_results"]:
        print(
            item["feature"],
            "PSI:", round(item["drift_score"], 4),
            "Drift:", item["drift_detected"],
        )

    print("REPORT:", OUTPUT_PATH)
    print("STATUS: PASS")
