# Random Forest — Threshold Selection

## Objective
Evaluate Random Forest classification thresholds on validation data.

## Best F1 Candidate

Threshold: 0.39 (0.40 produces identical reported metrics)

| Metric | Value |
|---|---:|
| Precision | 0.846154 |
| Recall | 0.647059 |
| F1 | 0.733333 |
| TP | 33 |
| FP | 6 |
| FN | 18 |
| TN | 1443 |

## Recall-Oriented Candidate

Threshold: 0.31

| Metric | Value |
|---|---:|
| Precision | 0.760870 |
| Recall | 0.686275 |
| F1 | 0.721649 |
| TP | 35 |
| FP | 11 |
| FN | 16 |
| TN | 1438 |

## Provisional Decision

- Primary candidate: 0.39
- Recall-oriented alternative: 0.31

Threshold 0.39 gives the highest observed F1 with fewer false alarms.
Threshold 0.31 detects two additional failures at the cost of five
additional false alarms.

## Limitations

- Validation contains only 51 positive records.
- Threshold selection is provisional.
- False-negative and false-positive business costs are not quantified.
- Test data remains untouched.

## Next Steps

1. Train XGBoost baseline.
2. Evaluate its validation performance.
3. Perform threshold analysis.
4. Compare all three models.
5. Select final model and threshold using validation.
6. Evaluate once on the untouched test set.
