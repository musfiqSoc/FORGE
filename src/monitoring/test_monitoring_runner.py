import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.monitoring.monitoring_runner import run_monitoring

reference = pd.read_csv(ROOT / "reports/monitoring/reference_data.csv")
sample = reference.sample(n=200, random_state=42).copy()

with TemporaryDirectory() as temp_dir:
    log_path = Path(temp_dir) / "test_predictions.jsonl"

    with log_path.open("w", encoding="utf-8") as file:
        for _, row in sample.iterrows():
            record = {
                "input_features": row.to_dict()
            }
            file.write(json.dumps(record) + "\n")

    report = run_monitoring(log_path=log_path)

    assert report["reference_records"] == 7000
    assert report["current_records"] == 200
    assert len(report["feature_results"]) == 6
    assert all(
        item["drift_score"] >= 0
        for item in report["feature_results"]
    )

    print("PASS: Exact training reference loaded")
    print("PASS: Temporary prediction batch processed")
    print("PASS: All six features monitored")
    print("PASS: PSI values are non-negative")
    print("PASS: Monitoring report generated")
    print("\nMONITORING INTEGRATION TEST: PASS")
