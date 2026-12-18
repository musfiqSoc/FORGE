# FORGE - Probability Calibration & Reliability Analysis

## 1. Scope
- Model: Random Forest baseline
- Evaluation split: Validation only
- Threshold: 0.23
- Records: 1,500
- Positive failures: 51
- No model retraining or threshold tuning.
- Final test set was not accessed.

## 2. Baseline Reliability Metrics

- Brier Score: 0.015713
- Log Loss: 0.168106
- ROC-AUC: 0.917035
- PR-AUC: 0.736043
- Mean predicted probability: 0.031437
- Actual failure rate: 0.034000

The mean predicted probability is close to the observed failure
rate, but this alone does not establish calibration.

## 3. Quantile Bin Analysis

The requested 10 quantile bins resulted in only 4 unique bins
because many Random Forest probabilities were identical.

The largest bin contained 1,132 records, demonstrating that
quantile binning was not sufficiently informative for this model.

## 4. Fixed Probability Bin Analysis

Nine probability ranges were evaluated.

Key observations:
- In the 2%-40% ranges, predicted probabilities generally
  exceeded observed failure rates.
- In the 40%-100% ranges, observed failure rates exceeded
  mean predicted probabilities.
- The 80%-100% bin contained only 9 records, all failures.

These are descriptive observations. Small bin sizes create
substantial statistical uncertainty.

## 5. TWF Missed Case Probability Analysis

- TWF-only missed cases: 8
- Mean predicted probability: 0.0469
- Minimum: 0.000
- Maximum: 0.155

Probability distribution:
- 0%-1%: 4 cases
- 1%-5%: 1 case
- 5%-10%: 1 case
- 10%-20%: 2 cases
- 20%-100%: 0 cases

All 8 cases were below the operational threshold of 0.23.

This indicates a potential blind spot for TWF-only cases under
the current feature set and model. The sample size is too small
to establish a generalizable failure pattern.

TWF and other failure-mode labels remain diagnostic-only and
must not be used as predictors.

## 6. Engineering Decisions

- Preserve the original Random Forest model.
- Do not change the operational threshold.
- Do not fit a calibration model on the same validation
  predictions used for evaluation.
- Keep the final test set untouched.
- Investigate calibration methods only in a separate,
  leakage-safe experiment if justified.

## 7. Limitations

- UCI AI4I 2020 is a synthetic dataset.
- Only 51 positive validation records are available.
- Reliability bins have uneven sample sizes.
- Observed bin failure rates are uncertain.
- Calibration does not establish production readiness.
- No causal interpretation is claimed.

## 8. Artifacts

- reports/calibration/baseline_reliability_metrics.json
- reports/calibration/reliability_bins.csv
- reports/calibration/reliability_diagram.png
- reports/calibration/fixed_reliability_bins.csv
- reports/calibration/twf_probability_analysis.csv
