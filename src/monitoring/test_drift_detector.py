import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.monitoring.drift_detector import detect_data_drift

train = pd.read_csv(ROOT / "data/processed/splits/train.csv")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",
]

reference = train[features].copy()
current_same = reference.copy()

baseline_results = detect_data_drift(reference, current_same)

assert len(baseline_results) == 6
assert not baseline_results["drift_detected"].any()

current_shifted = reference.copy()
current_shifted["Torque [Nm]"] += 20
current_shifted["Tool wear [min]"] += 100

shifted_results = detect_data_drift(reference, current_shifted)

torque_drift = shifted_results.loc[
    shifted_results["feature"] == "Torque [Nm]",
    "drift_detected",
].iloc[0]

wear_drift = shifted_results.loc[
    shifted_results["feature"] == "Tool wear [min]",
    "drift_detected",
].iloc[0]

assert torque_drift
assert wear_drift

print("PASS: Identical distributions produce no drift alerts")
print("PASS: Shifted Torque distribution detected")
print("PASS: Shifted Tool wear distribution detected")
print("\n===== CONTROLLED DRIFT TEST =====")
print(shifted_results.to_string(index=False))
print("\nDRIFT DETECTOR TEST: PASS")
