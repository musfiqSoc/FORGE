# Logistic Regression — Threshold Selection

## Objective
Evaluate validation thresholds for imbalanced machine failure
classification.

## Validation Results

### Best F1 — Unconstrained

Threshold: 0.23

| Metric | Value |
|---|---:|
| Precision | 0.458333 |
| Recall | 0.431373 |
| F1 | 0.444444 |
| TP | 22 |
| FP | 26 |
| FN | 29 |
| TN | 1423 |

### Best F1 Under Recall >= 50%

Threshold: 0.13

| Metric | Value |
|---|---:|
| Precision | 0.276596 |
| Recall | 0.509804 |
| F1 | 0.358621 |
| TP | 26 |
| FP | 68 |
| FN | 25 |
| TN | 1381 |

## Engineering Interpretation

Threshold 0.23 provides the highest observed F1.
However, it detects only 43.14% of validation failures.

Threshold 0.13 satisfies the exploratory minimum recall
constraint of 50%, at the cost of additional false alarms.

## Provisional Operating Candidates

- F1-oriented: 0.23
- Recall-oriented: 0.13

Neither threshold is declared production-optimal.

## Limitations

- Business costs for false negatives and false positives
  have not been quantified.
- Validation results are based on 51 positive records.
- Threshold selection must be repeated for competing models.
- The test set remains untouched.

## Next Steps

1. Train Random Forest baseline.
2. Evaluate validation metrics at threshold 0.50.
3. Perform threshold analysis.
4. Compare Logistic Regression, Random Forest and XGBoost.
5. Select the final model and operating threshold using validation.
6. Evaluate once on the untouched test set.
