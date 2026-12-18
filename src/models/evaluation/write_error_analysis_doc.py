from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/error_analysis.md"
DOC.parent.mkdir(parents=True, exist_ok=True)

content = """# FORGE — Validation Error Analysis

## 1. Scope

- Dataset: UCI AI4I 2020 Predictive Maintenance (synthetic)
- Evaluation split: Validation
- Model: Random Forest baseline
- Fixed decision threshold: 0.23
- Test set was not used for this investigation.
- No model retraining or threshold tuning was performed.

## 2. Validation Error Summary

| Outcome | Count |
|---|---:|
| True Positive | 38 |
| True Negative | 1430 |
| False Positive | 19 |
| False Negative | 13 |
| Total | 1500 |

## 3. Sensor Profile Findings

Compared with correctly detected failures, missed failures had:

- Lower mean torque: 35.40 Nm vs 51.96 Nm.
- Higher mean rotational speed: 1665.46 rpm vs 1489.13 rpm.
- Higher mean tool wear: 166.92 min vs 149.24 min.

False positives had mean torque 57.43 Nm and mean rotational speed 1334.89 rpm.

These are descriptive group-level associations, not causal explanations.

## 4. Failure Mode Diagnostic Audit

| Failure mode | Actual positive records | Detected | Missed | Detection rate |
|---|---:|---:|---:|---:|
| TWF | 8 | 0 | 8 | 0.00% |
| HDF | 12 | 11 | 1 | 91.67% |
| PWF | 15 | 13 | 2 | 86.67% |
| OSF | 17 | 17 | 0 | 100.00% |
| RNF | 0 | 0 | 0 | N/A |

Failure mode columns were used only as post-event diagnostic labels. They were not model predictors.

## 5. TWF Case Investigation

All 8 validation records with TWF=1 were false negatives.

Observed ranges:

- Tool wear: 200–225 min
- Torque: 23.3–48.0 Nm
- Rotational speed: 1323–1922 rpm
- Predicted failure probability: 0.000–0.155

All eight had TWF=1 and HDF=PWF=OSF=RNF=0.

This suggests a potential model blind spot for TWF-only cases under the current feature representation. The sample is small, so this finding requires cautious interpretation.

TWF must not be used as an input feature because it is a post-event diagnostic label and would introduce target leakage.

## 6. Engineering Interpretation

The model appears to detect several failure patterns more reliably than TWF-only cases. Lower torque and varying rotational speed may contribute to missed detections, but the current analysis does not establish causality.

The dataset is synthetic. These findings cannot establish real-world machine performance.

## 7. Limitations

- Validation failure-mode sample counts are small.
- Group averages can hide individual patterns.
- Failure-mode labels may overlap or disagree with the main target.
- No causal inference was performed.
- The final test set remains frozen and was not reused.

## 8. Recommended Next Steps

1. Review TWF-only cases and their feature distributions.
2. Inspect probability calibration and score distributions on validation.
3. Consider failure-mode-aware evaluation as a diagnostic analysis, not as a predictor.
4. Evaluate robustness across machine types and sensor ranges.
5. Preserve the existing final test result; any new model requires a separately governed evaluation protocol.
"""

DOC.write_text(content, encoding="utf-8")

print("DOCUMENT:", DOC)
print("BYTES:", DOC.stat().st_size)
print("STATUS: PASS")
