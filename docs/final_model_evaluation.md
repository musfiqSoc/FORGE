# FORGE — Final Model Evaluation

## 1. Final Model Decision

Selected model: Random Forest Classifier  
Model artifact: `artifacts/models/random_forest_baseline.joblib`  
Preprocessor: `artifacts/preprocessors/tree_preprocessor.joblib`  
Decision threshold: 0.23  
Evaluation split: Test (15%)

The default Random Forest model was selected over the weighted alternatives because it provided a strong balance between failure detection and false-alarm control under the project's business policy.

## 2. Business Decision Policy

The project prioritizes missed machine failures (False Negatives) over false alarms (False Positives).

Minimum target recall: 70%

The threshold was selected using validation data only. The test set remained untouched during model and threshold selection.

## 3. Validation vs Final Test Performance

| Metric | Validation | Final Test |
|---|---:|---:|
| PR-AUC | 0.7360 | 0.8283 |
| Precision | 68.52% | 65.71% |
| Recall | 72.55% | 90.20% |
| F1-score | 0.7048 | 0.7603 |
| ROC-AUC | 0.9170 | 0.9662 |
| False Positives | 17 | 24 |
| False Negatives | 14 | 5 |

## 4. Final Test Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1425 (TN) | 24 (FP) |
| Actual Failure | 5 (FN) | 46 (TP) |

Out of 51 actual failure cases:
- 46 were detected.
- 5 were missed.

Out of 1449 normal cases:
- 1425 were correctly classified.
- 24 generated false alarms.

## 5. Business Interpretation

The final test recall was 90.20%, exceeding the minimum 70% target.

The model detected most failure cases, but produced 24 false alarms. In a real maintenance workflow, these alerts could create additional inspection workload.

The selected threshold reflects the project's stated preference for reducing missed failures. It is not a universally optimal operating threshold.

## 6. Evaluation Integrity

- Model training used training data only.
- Model and threshold selection used validation data.
- Final test evaluation used the preselected model and threshold.
- No retraining or threshold tuning was performed on the test set.
- The final test report is stored at `reports/experiments/final_test_evaluation.json`.

## 7. Limitations

- The UCI AI4I 2020 dataset is synthetic.
- The test set contains only 51 positive failure records.
- Test performance is an estimate, not a guarantee of future performance.
- Results do not establish real-world or production readiness.
- Real deployment would require validation on representative industrial data, operational monitoring, and maintenance-cost analysis.

## 8. Final Engineering Decision

The default Random Forest model with threshold 0.23 is the selected benchmark for the current FORGE prototype.

It satisfies the project's recall-oriented evaluation policy on the held-out test set. Further work will focus on explainability, error analysis, robustness, and monitoring design before any production-readiness claim.
