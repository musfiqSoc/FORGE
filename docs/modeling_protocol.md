# FORGE - Modeling Protocol

## 1. Objective
Develop and compare machine failure classification models
using the AI4I 2020 Predictive Maintenance Dataset.

## 2. Dataset
- Train: 7000
- Validation: 1500
- Test: 1500
- Positive class: Machine failure = 1
- Training failure records: 237
- Training failure rate: 3.386%

## 3. Candidate Models
1. Logistic Regression
2. Random Forest
3. XGBoost

## 4. Imbalance Strategy
- Establish default model baselines.
- Compare class-weighted models where supported.
- Evaluate XGBoost with an appropriate positive-class weight.
- Do not apply SMOTE before baseline comparison.

## 5. Evaluation Metrics
Primary:
- PR-AUC

Supporting:
- Recall
- Precision
- F1-score
- ROC-AUC
- Confusion Matrix

Additional analysis:
- False Negative count
- False Positive count
- Per-class performance
- Threshold-dependent performance

## 6. Validation Strategy
- Fit models using training data only.
- Use validation data for model comparison and threshold selection.
- Keep test data untouched until final evaluation.
- Do not select models using test performance.

## 7. Threshold Selection
Evaluate multiple classification thresholds.
Analyze the trade-off between recall and precision.
Document the selected operating threshold and its rationale.

## 8. Reproducibility
- Fixed random state: 42
- Preserve model configurations.
- Save experiment metrics and artifacts.
- Record package versions and experiment decisions.

## 9. Important Limitations
- AI4I 2020 is a synthetic dataset.
- Results do not establish real-world industrial performance.
- Failure prediction performance must be validated on real operational data.
- No causal claims will be made from feature importance.

## 10. Current Status
- Data integrity audit: PASS
- Dataset split: PASS
- Preprocessing validation: PASS
- Preprocessing readiness: PASS
- Model training: NOT STARTED
