import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.monitoring.outcome_logger import log_outcome

with TemporaryDirectory() as temp_dir:
    test_path = Path(temp_dir) / "outcomes.jsonl"

    record = log_outcome(
        prediction_id="test-prediction-001",
        actual_failure=1,
        outcome_path=test_path
    )

    with test_path.open(encoding="utf-8") as file:
        saved = json.loads(file.readline())

    assert saved["prediction_id"] == "test-prediction-001"
    assert saved["actual_failure"] == 1
    assert "outcome_timestamp" in saved

    print("PASS: Outcome record created")
    print("PASS: Prediction ID stored")
    print("PASS: Actual failure label stored")
    print("PASS: UTC timestamp stored")
    print("PASS: JSONL record readable")
    print("\nOUTCOME LOGGER TEST: PASS")
