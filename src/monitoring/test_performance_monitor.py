import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.monitoring import performance_monitor as monitor

with TemporaryDirectory() as temp_dir:
    temp = Path(temp_dir)

    predictions = [
        {"prediction_id": "p1", "prediction": 1},
        {"prediction_id": "p2", "prediction": 1},
        {"prediction_id": "p3", "prediction": 0},
        {"prediction_id": "p4", "prediction": 0},
    ]

    outcomes = [
        {"prediction_id": "p1", "actual_failure": 1},
        {"prediction_id": "p2", "actual_failure": 0},
        {"prediction_id": "p3", "actual_failure": 1},
        {"prediction_id": "p4", "actual_failure": 0},
    ]

    prediction_path = temp / "predictions.jsonl"
    outcome_path = temp / "outcomes.jsonl"
    output_path = temp / "report.json"

    prediction_path.write_text(
        "\n".join(json.dumps(x) for x in predictions),
        encoding="utf-8"
    )
    outcome_path.write_text(
        "\n".join(json.dumps(x) for x in outcomes),
        encoding="utf-8"
    )

    monitor.PREDICTION_PATH = prediction_path
    monitor.OUTCOME_PATH = outcome_path
    monitor.OUTPUT_PATH = output_path

    report = monitor.run_performance_monitoring()

    assert report["evaluated_records"] == 4
    assert report["precision"] == 0.5
    assert report["recall"] == 0.5
    assert report["f1"] == 0.5
    assert report["confusion_matrix"]["false_positive"] == 1
    assert report["confusion_matrix"]["false_negative"] == 1
    assert output_path.exists()

    print("PASS: Prediction and outcome records matched")
    print("PASS: Precision, Recall and F1 calculated")
    print("PASS: Confusion matrix validated")
    print("PASS: Report saved")

    print("\nPERFORMANCE MONITORING TEST: PASS")
