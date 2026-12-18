# FORGE — SHAP Explainability Analysis

## 1. Objective

Explain the trained Random Forest model's feature contributions using SHAP (SHapley Additive exPlanations).

The purpose is to understand which input features influence the model's machine-failure predictions.

## 2. Experimental Setup

- Model: RandomForestClassifier
- Model artifact: `artifacts/models/random_forest_baseline.joblib`
- Preprocessor: `artifacts/preprocessors/tree_preprocessor.joblib`
- Explainer: SHAP TreeExplainer
- Background dataset: 200 training samples
- Explanation dataset: 300 validation samples
- Random state: 42
- Test dataset: Not used

## 3. Global Feature Importance

Importance is calculated as mean absolute SHAP value across the explained validation samples.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | Torque | 0.030175 |
| 2 | Air temperature | 0.020157 |
| 3 | Tool wear | 0.016934 |
| 4 | Rotational speed | 0.016230 |
| 5 | Process temperature | 0.009462 |
| 6 | Type_L | 0.002760 |
| 7 | Type_M | 0.001009 |
| 8 | Type_H | 0.000691 |

## 4. Engineering Interpretation

Torque has the highest mean absolute SHAP value among the model's input features.

Air temperature, Tool wear, and Rotational speed also contribute meaningfully to model predictions.

The one-hot encoded machine-type features have comparatively smaller global contributions in this explanation sample.

These results describe model behavior and feature contribution, not causal relationships or universal industrial failure mechanisms.

## 5. Numerical Validation

Observed maximum SHAP reconstruction error: 0.0199.

The SHAP additivity check was disabled after a numerical compatibility discrepancy. Reconstruction was independently compared against the model's predicted positive-class probabilities.

Therefore, the current SHAP output is treated as an approximate explanation. Exact probability decomposition is not claimed.

## 6. Artifacts

- `reports/explainability/global_feature_importance.csv`
- `reports/explainability/shap_global_importance.png`

## 7. Limitations

- Explanations cover a random sample of 300 validation records, not the entire dataset.
- Background data contains 200 training records.
- Correlated sensor features can influence how SHAP distributes contributions.
- Global importance does not explain the direction of a feature's effect.
- SHAP explanations do not establish causality.
- The underlying UCI AI4I 2020 dataset is synthetic.

## 8. Next Steps

- Analyze SHAP beeswarm plots to inspect contribution direction and distribution.
- Investigate individual failure and normal predictions.
- Examine feature dependence and interactions where useful.
- Preserve the distinction between model explanation and causal engineering conclusions.

## 9. SHAP Beeswarm Analysis

The beeswarm plot shows the distribution and direction of feature contributions across 300 validation observations.

### Observations

- Torque: High values generally show positive SHAP contributions, with several observations producing large positive contributions.
- Air temperature: Higher values generally show positive contributions.
- Tool wear: Higher values generally contribute positively to failure predictions.
- Rotational speed: Contributions are mixed and do not show a simple monotonic pattern.
- Process temperature: Several high-value observations show negative contributions.
- Machine Type: One-hot encoded categories show relatively small contributions.

### Engineering Interpretation

Torque and Tool wear show patterns consistent with the global importance ranking and deserve further investigation.

Rotational speed requires more careful analysis because its contribution pattern is mixed.

Air temperature and Process temperature are correlated sensor measurements. Their SHAP contributions should not be interpreted independently as causal effects.

### Visual Artifact

- `reports/explainability/shap_beeswarm.png`

The observations describe the model's behavior on the sampled validation records, not universal physical relationships or causal effects.

## 10. Local SHAP Analysis

Two correctly classified validation observations were selected to inspect individual prediction behavior.

### Case A — Correctly Detected Failure

- Validation row index: 13
- Actual label: Failure (1)
- Predicted label: Failure (1)
- Predicted probability: 0.62
- Decision threshold: 0.23
- Reconstruction error: 0.0049

Top feature contributions:

| Feature | SHAP Value |
|---|---:|
| Tool wear | +0.402704 |
| Rotational speed | +0.084731 |
| Torque | +0.061786 |
| Process temperature | +0.026096 |
| Type_L | +0.025396 |

Tool wear was the dominant positive contributor in this individual failure prediction.

### Case B — Correctly Classified Normal

- Validation row index: 0
- Actual label: Normal (0)
- Predicted label: Normal (0)
- Predicted probability: 0.00
- Decision threshold: 0.23
- Reconstruction error: 0.0001

Top feature contributions:

| Feature | SHAP Value |
|---|---:|
| Air temperature | -0.058882 |
| Rotational speed | +0.040553 |
| Torque | -0.008987 |
| Process temperature | +0.007147 |
| Tool wear | -0.006463 |

Air temperature was the largest negative contributor in this individual normal prediction.

### Engineering Interpretation

Global importance and local feature contributions are not interchangeable.

Torque had the highest global mean absolute SHAP importance, while Tool wear dominated the selected failure case.

This demonstrates that different sensor features can dominate different individual predictions.

These two selected observations are illustrative cases, not a statistically representative sample of all predictions.

### Local Explanation Artifacts

- `reports/explainability/shap_local_failure.png`
- `reports/explainability/shap_local_normal.png`
- `reports/explainability/local_explanation_summary.csv`
