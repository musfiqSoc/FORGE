# FORGE - Provisional Model Selection Decision

## Decision Status
Provisional - Validation Based

## Business Policy
- Primary concern: False Negatives (missed machine failures).
- Minimum target recall: 70%.
- False positives must remain operationally manageable.

## Selected Primary Candidate
- Model: Random Forest (Default)
- Threshold: 0.23
- Precision: 0.666667
- Recall: 0.745098
- F1: 0.703704
- TP: 38
- FP: 19
- FN: 13
- TN: 1430

## Backup Candidate
- Model: XGBoost (Default)
- Threshold: 0.26
- Precision: 0.734694
- Recall: 0.705882
- F1: 0.720000
- TP: 36
- FP: 13
- FN: 15
- TN: 1436

## Rationale
Random Forest at threshold 0.23 is selected provisionally
because it detects more failures and produces fewer false negatives
than the other leading candidates.

Compared with Random Forest threshold 0.26:
- One additional failure is detected.
- Two additional false alarms are generated.
- F1 decreases only marginally.

This trade-off is consistent with the declared FN-priority policy.

XGBoost remains a backup because it offers higher precision
and fewer false alarms, but misses two additional failures.

## Integrity Constraints
- Selection uses validation data only.
- Test set remains untouched.
- No production-readiness claim is made.
- Validation contains only 51 positive cases.
- The dataset is synthetic (UCI AI4I 2020).

## Next Step
Run one final evaluation on the untouched test set after
confirming the selected model and threshold.
