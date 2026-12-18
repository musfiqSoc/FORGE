# XGBoost Threshold Selection

## Evaluation Protocol
- Model: XGBoost baseline
- Evaluation split: Validation
- Validation records: 1500
- Positive records: 51
- Threshold range: 0.01 to 0.99
- Test set: Untouched

## Primary Candidate

Threshold: 0.26
- Precision: 0.7347
- Recall: 0.7059
- F1: 0.7200
- TP: 36
- FP: 13
- FN: 15
- TN: 1436

Reason:
Highest F1 among evaluated thresholds.

## Alternative Candidate

Threshold: 0.40
- Precision: 0.8421
- Recall: 0.6275
- F1: 0.7191
- TP: 32
- FP: 6
- FN: 19
- TN: 1443

Reason:
Higher precision and fewer false alarms.

## Decision

Threshold 0.26 is the provisional primary candidate.
Threshold 0.40 is retained as a precision-oriented alternative.

This decision is based on validation results only.
No business cost matrix has been established yet.
The threshold is not production-approved.

Final threshold selection and evaluation must follow
the project's modeling protocol without using the test
set during model or threshold selection.
