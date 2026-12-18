# FORGE - Model Selection Analysis

## 1. Objective

Compare Logistic Regression, Random Forest, and XGBoost
using validation performance and optimized classification thresholds.

## 2. Baseline Comparison

All models were evaluated on the validation split at threshold 0.50.

| Model | PR-AUC | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3565 | 0.8000 | 0.1569 | 0.2623 | 0.8427 |
| Random Forest | 0.7360 | 0.8387 | 0.5098 | 0.6341 | 0.9170 |
| XGBoost | 0.7353 | 0.8529 | 0.5686 | 0.6824 | 0.9409 |

## 3. Optimized Threshold Comparison

Thresholds were selected using validation data by maximizing F1.

| Model | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.23 | 0.4583 | 0.4314 | 0.4444 | 22 | 26 | 29 | 1423 |
| Random Forest | 0.39 | 0.8462 | 0.6471 | 0.7333 | 33 | 6 | 18 | 1443 |
| XGBoost | 0.26 | 0.7347 | 0.7059 | 0.7200 | 36 | 13 | 15 | 1436 |

## 4. Engineering Interpretation

Random Forest achieved the highest validation F1 score
and fewer false positives at its selected threshold.

XGBoost achieved higher recall and detected more failure cases,
but generated more false positives.

The preferred model depends on the operational cost of missed failures
versus unnecessary maintenance alerts.

## 5. Provisional Decision

- Primary candidate: Random Forest, threshold 0.39.
- Alternative candidate: XGBoost, threshold 0.26.
- Logistic Regression: retained as a baseline reference.

This is a provisional validation-based decision, not production approval.

## 6. Evaluation Integrity

- Training split used for model fitting.
- Validation split used for model and threshold selection.
- Test split remains untouched.
- No final test evaluation has been performed.
- No operational cost matrix has been established.
- Dataset is synthetic (UCI AI4I 2020).

## 7. Next Steps

1. Class-weight comparison.
2. Reassess model performance and threshold trade-offs.
3. Finalize candidate selection.
4. Evaluate the selected model once on the untouched test set.
5. Perform explainability and robustness analysis.
