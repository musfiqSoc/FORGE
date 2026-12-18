from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

checks = []

def check(condition, message):
    checks.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}: {message}")

base = ROOT / "reports/calibration"

required_files = [
    base / "baseline_reliability_metrics.json",
    base / "reliability_bins.csv",
    base / "reliability_diagram.png",
    base / "fixed_reliability_bins.csv",
    base / "twf_probability_analysis.csv",
    ROOT / "docs/probability_calibration.md",
]

for path in required_files:
    check(path.exists() and path.stat().st_size > 0,
          f"Artifact exists: {path.relative_to(ROOT)}")

with open(base / "baseline_reliability_metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)

check(metrics["evaluation_split"] == "validation", "Validation-only evaluation")
check(metrics["total_records"] == 1500, "Validation record count = 1500")
check(metrics["positive_records"] == 51, "Validation positive count = 51")
check(np.isfinite(metrics["brier_score"]), "Brier Score is finite")
check(np.isfinite(metrics["log_loss"]), "Log Loss is finite")

fixed = pd.read_csv(base / "fixed_reliability_bins.csv")
check(int(fixed["records"].sum()) == 1500, "Fixed bins cover 1500 records")
check(int(fixed["failures"].sum()) == 51, "Fixed bins cover 51 failures")
check(len(fixed) == 9, "Fixed probability ranges = 9")

twf = pd.read_csv(base / "twf_probability_analysis.csv")
check(len(twf) == 8, "TWF investigation cases = 8")
check(
    pd.to_numeric(twf["failure_probability"], errors="coerce").notna().all()
    if "failure_probability" in twf.columns
    else any(
        pd.to_numeric(twf[c], errors="coerce").notna().all()
        for c in ["probability", "predicted_probability"]
        if c in twf.columns
    ),
    "TWF probabilities are numeric"
)

doc = (ROOT / "docs/probability_calibration.md").read_text(encoding="utf-8-sig")

sections = [
    "Baseline Reliability Metrics",
    "Quantile Bin Analysis",
    "Fixed Probability Bin Analysis",
    "TWF Missed Case Probability Analysis",
    "Engineering Decisions",
    "Limitations",
    "Artifacts",
]

for section in sections:
    check(section in doc, f"Documentation section: {section}")

print("\nChecks passed:", sum(checks), "/", len(checks))
print("FINAL STATUS:", "PASS" if all(checks) else "FAIL")

if not all(checks):
    raise SystemExit(1)
