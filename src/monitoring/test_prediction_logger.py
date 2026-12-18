import json
from pathlib import Path
from tempfile import TemporaryDirectory

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.monitoring.prediction_logger import log_prediction

with TemporaryDirectory() as temp_dir:
    log_path = Path(temp_dir) / "test_predictions.jsonl"

    record = log_prediction(
        input_features={
            "Air temperature [K]": 300.5,
            "Process temperature [K]": 310.2,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 45.0,
            "Tool wear [min]": 120,
            "Type": "L",
        },
        probability=0.65,
        threshold=0.23,
        model_version="forge-rf-v1",
        log_path=log_path,
    )

    with log_path.open(encoding="utf-8") as file:
        saved = json.loads(file.readline())

    assert saved["prediction"] == 1
    assert saved["probability"] == 0.65
    assert saved["threshold"] == 0.23
    assert saved["model_version"] == "forge-rf-v1"
    assert saved["input_features"]["Type"] == "L"
    assert saved["prediction_id"]
    assert saved["timestamp_utc"]
    assert record == saved

    print("PASS: Prediction record created")
    print("PASS: Probability and threshold stored")
    print("PASS: Prediction decision correct")
    print("PASS: Model version and input features stored")
    print("PASS: Unique ID and UTC timestamp stored")
    print("PASS: JSONL record readable")
    print("\nLOGGER TEST: PASS")

