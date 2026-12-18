# FORGE — Model Robustness & Sensitivity Analysis

## 1. Scope
This analysis evaluates prediction sensitivity to individual sensor perturbations.
It uses the validation split only.

- Model: Random Forest baseline
- Decision threshold: 0.23
- Validation records: 1,500
- Baseline predicted failures: 57
- Training and model parameters: unchanged
- Final test split: not accessed

## 2. Methodology
For each numeric sensor, additive perturbations were applied at:
- -1.0, -0.5, -0.25, -0.1 standard deviations
- +0.1, +0.25, +0.5, +1.0 standard deviations

Standard deviations were calculated from the training split only
using population standard deviation (ddof=0).

Negative perturbed sensor values were clipped to zero.
The analysis recorded prediction flips, probability shifts,
clipped values, and values outside the training range.

Total experiments: 40.

## 3. Key Findings

### Tool wear
- +1.0 sigma: 274 prediction flips (18.27%)
- -1.0 sigma: 19 prediction flips (1.27%)
- At -1.0 sigma, 469 values were clipped to zero.

Tool wear shows substantial prediction sensitivity, especially
for positive perturbations. Clipping makes negative perturbation
results less directly comparable.

### Torque
- +1.0 sigma: 206 prediction flips (13.73%)
- -1.0 sigma: 96 prediction flips (6.40%)

### Rotational speed
- -1.0 sigma: 179 prediction flips (11.93%)
- +1.0 sigma: 50 prediction flips (3.33%)

### Temperature
- Air temperature:
  - +1.0 sigma: 68 flips (4.53%)
  - -1.0 sigma: 23 flips (1.53%)
- Process temperature:
  - -1.0 sigma: 35 flips (2.33%)
  - +1.0 sigma: 25 flips (1.67%)

## 4. Engineering Interpretation
The model is most sensitive to Tool wear and Torque under the
tested perturbations. Rotational speed also produces meaningful
prediction changes.

These results describe model response to controlled input changes.
They do not establish causal relationships, sensor fault tolerance,
or real-world failure detection performance.

A prediction flip is not necessarily a change from correct to
incorrect prediction.

## 5. Limitations
- UCI AI4I 2020 is a synthetic predictive-maintenance dataset.
- Only individual numeric features were perturbed.
- Combined sensor noise and categorical Type perturbations were
  not evaluated in this phase.
- Zero clipping affects negative Tool wear perturbations.
- Perturbations can move observations outside the training range.
- Validation results do not establish production robustness.
- No retraining, threshold tuning, or test-set evaluation occurred.

## 6. Engineering Decisions
- Preserve the selected Random Forest model.
- Preserve the operational threshold of 0.23.
- Do not retrain based on this sensitivity analysis.
- Treat Tool wear and Torque as important input-stability concerns.
- Consider sensor-range validation and input-quality monitoring
  in the serving layer.

## 7. Artifacts
- reports/robustness/baseline_predictions.csv
- reports/robustness/baseline_stability_summary.json
- reports/robustness/individual_sensor_sensitivity.csv
  (preliminary percentage-based analysis; not used for conclusions)
- reports/robustness/individual_sensor_std_sensitivity.csv
- reports/robustness/individual_sensor_std_sensitivity_summary.json
- docs/robustness_analysis.md

## 8. Final Status
Individual sensor sensitivity analysis completed.
The results are documented with methodological limitations.
No further sensitivity experiments are planned for this phase.
