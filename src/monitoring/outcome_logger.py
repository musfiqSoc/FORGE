import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_OUTCOME_PATH = Path("reports/monitoring/outcome_logs.jsonl")


def log_outcome(
    prediction_id,
    actual_failure,
    outcome_path=DEFAULT_OUTCOME_PATH
):
    if not isinstance(prediction_id, str) or not prediction_id.strip():
        raise ValueError("prediction_id must be a non-empty string")

    if actual_failure not in (0, 1):
        raise ValueError("actual_failure must be 0 or 1")

    record = {
        "prediction_id": prediction_id,
        "actual_failure": int(actual_failure),
        "outcome_timestamp": datetime.now(timezone.utc).isoformat()
    }

    outcome_path = Path(outcome_path)
    outcome_path.parent.mkdir(parents=True, exist_ok=True)

    with outcome_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

    return record
