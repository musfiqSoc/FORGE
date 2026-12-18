import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.api import main

client = TestClient(main.app)

response = client.get("/health")
assert response.status_code == 200
assert response.json()["status"] == "healthy"
print("PASS: Health endpoint")

payload = {
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100,
    "Type": "L"
}

with TemporaryDirectory() as temp_dir:
    main.LOG_PATH = Path(temp_dir) / "predictions.jsonl"

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    result = response.json()
    assert result["prediction"] in (0, 1)
    assert 0 <= result["failure_probability"] <= 1
    assert result["threshold"] == 0.23
    assert result["prediction_id"]
    assert main.LOG_PATH.exists()

    print("PASS: Prediction endpoint")
    print("PASS: Probability and threshold returned")
    print("PASS: Prediction ID generated")
    print("PASS: Prediction logged")

    invalid_payload = payload.copy()
    invalid_payload["Type"] = "INVALID"

    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
    print("PASS: Invalid input rejected")

print("\nFORGE API INTEGRATION TEST: PASS")
