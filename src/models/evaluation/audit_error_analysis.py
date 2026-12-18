from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports/error_analysis"
DOC = ROOT / "docs/error_analysis.md"

checks = []

def check(name, condition):
    status = bool(condition)
    checks.append(status)
    print(f"{'PASS' if status else 'FAIL'}: {name}")

required_files = [
    "false_negatives.csv",
    "false_positives.csv",
    "error_summary.json",
    "error_group_profile.csv",
    "failure_mode_audit.csv",
    "twf_case_investigation.csv"
]

for filename in required_files:
    check(f"Artifact exists: {filename}", (REPORTS / filename).exists())

fn = pd.read_csv(REPORTS / "false_negatives.csv")
fp = pd.read_csv(REPORTS / "false_positives.csv")
profile = pd.read_csv(REPORTS / "error_group_profile.csv")
modes = pd.read_csv(REPORTS / "failure_mode_audit.csv")
twf = pd.read_csv(REPORTS / "twf_case_investigation.csv")

check("False Negative records = 13", len(fn) == 13)
check("False Positive records = 19", len(fp) == 19)
check("Profile contains 4 prediction groups", profile["group"].nunique() == 4)
check("Profile contains 20 feature rows", len(profile) == 20)
check("Failure mode rows = 5", len(modes) == 5)
check("TWF investigation records = 8", len(twf) == 8)
check("All TWF cases are missed", (twf["error_type"] == "False Negative").all())

twf_audit = modes.loc[modes["failure_mode"] == "TWF"].iloc[0]
check("TWF missed cases = 8", twf_audit["false_negative_missed"] == 8)
check("TWF detection rate = 0", twf_audit["detection_rate"] == 0)

doc_text = DOC.read_text(encoding="utf-8")

sections = [
    "Validation Error Summary",
    "Sensor Profile Findings",
    "Failure Mode Diagnostic Audit",
    "TWF Case Investigation",
    "Engineering Interpretation",
    "Limitations",
    "Recommended Next Steps"
]

for section in sections:
    check(f"Documentation section: {section}", section in doc_text)

print("\n===== FINAL ERROR ANALYSIS AUDIT =====")
print(f"Checks passed: {sum(checks)}/{len(checks)}")
print("FINAL STATUS:", "PASS" if all(checks) else "FAIL")
