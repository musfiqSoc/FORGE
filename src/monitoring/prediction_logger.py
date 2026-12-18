import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = ROOT / "reports" / "monitoring" / "prediction_logs.jsonl"


def log_prediction(
    input_features: dict,
    probability: float,
    threshold: float,
    model_version: str,
    log_path: Path = DEFAULT_LOG_PATH,
) -> dict:
    """Validate and append one prediction record to a JSONL log."""

    if not isinstance(input_features, dict) or not input_features:
        raise ValueError("input_features must be a non-empty dictionary")

    probability = float(probability)
    threshold = float(threshold)

    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")

    prediction = int(probability >= threshold)

    record = {
        "prediction_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "probability": probability,
        "threshold": threshold,
        "prediction": prediction,
        "input_features": input_features,
    }

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    serialized = json.dumps(record, allow_nan=False)

    with log_path.open("a", encoding="utf-8") as file:
        file.write(serialized + "\n")

    return record
