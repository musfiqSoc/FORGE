import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

required = [
    "reports/robustness/baseline_predictions.csv",
    "reports/robustness/baseline_stability_summary.json",
    "reports/robustness/individual_sensor_std_sensitivity.csv",
    "reports/robustness/individual_sensor_std_sensitivity_summary.json",
    "docs/robustness_analysis.md",
]

checks = 0

for relative in required:
    path = ROOT / relative
    assert path.is_file(), f"Missing artifact: {relative}"
    print(f"PASS: {relative}")
    checks += 1

results = pd.read_csv(
    ROOT / "reports/robustness/individual_sensor_std_sensitivity.csv"
)
summary = json.loads(
    (ROOT / "reports/robustness/individual_sensor_std_sensitivity_summary.json")
    .read_text(encoding="utf-8")
)

assert len(results) == 40
assert results["feature"].nunique() == 5
assert results["perturbation_sigma"].nunique() == 8
assert results["prediction_flips"].notna().all()
assert results["mean_absolute_probability_shift"].notna().all()
assert summary["split"] == "validation"
assert summary["records"] == 1500
assert summary["model_retrained"] is False
assert summary["threshold_changed"] is False
assert summary["test_split_accessed"] is False

print("PASS: 40 sensitivity experiments recorded")
print("PASS: 5 numeric features and 8 perturbation levels")
print("PASS: Sensitivity metrics are present")
print("PASS: Validation-only and no-retraining safeguards")

doc = (ROOT / "docs/robustness_analysis.md").read_text(encoding="utf-8")
for section in [
    "Methodology",
    "Key Findings",
    "Engineering Interpretation",
    "Limitations",
    "Engineering Decisions",
    "Artifacts",
]:
    assert section in doc, f"Missing documentation section: {section}"
    print(f"PASS: Documentation - {section}")
    checks += 1

print(f"\nAUDIT CHECKS PASSED: {checks + 5}")
print("ROBUSTNESS FINAL STATUS: PASS")
