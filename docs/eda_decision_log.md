# FORGE — EDA Decision Log

## 1. Project Context

Project: FORGE — Industrial Predictive Maintenance System
Dataset: UCI AI4I 2020 Predictive Maintenance Dataset
Task: Binary Classification — Machine Failure Prediction

Dataset note:
AI4I 2020 is a synthetic predictive-maintenance dataset.
Results from this dataset must not be presented as proof of real factory deployment performance.

## 2. Dataset Overview

- Total records: 10,000
- Total columns: 14
- Missing values: 0
- Duplicate rows: 0
- Unique Product IDs: 10,000

### Target Distribution

| Target | Records | Percentage |
|---|---:|---:|
| Normal (0) | 9,661 | 96.61% |
| Failure (1) | 339 | 3.39% |

Class imbalance is significant. Accuracy alone will not be an adequate evaluation metric.

## 3. Numerical EDA Findings

### Feature Statistics

| Feature | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| Air temperature [K] | 300.005 | 2.000 | 295.3 | 300.1 | 304.5 |
| Process temperature [K] | 310.006 | 1.484 | 305.7 | 310.1 | 313.8 |
| Rotational speed [rpm] | 1538.776 | 179.284 | 1168 | 1503 | 2886 |
| Torque [Nm] | 39.987 | 9.969 | 3.8 | 40.1 | 76.6 |
| Tool wear [min] | 107.951 | 63.654 | 0 | 108 | 253 |

### Skewness

| Feature | Skewness |
|---|---:|
| Air temperature | 0.114 |
| Process temperature | 0.015 |
| Rotational speed | 1.993 |
| Torque | -0.010 |
| Tool wear | 0.027 |

Observation:
Rotational speed shows strong right skewness. Its distribution and extreme values require further investigation.

### Correlation with Machine Failure

| Feature | Correlation |
|---|---:|
| Torque | +0.1913 |
| Tool wear | +0.1054 |
| Air temperature | +0.0826 |
| Process temperature | +0.0359 |
| Rotational speed | -0.0442 |

### Sensor Feature Relationships

- Air temperature vs Process temperature: +0.876
- Rotational speed vs Torque: -0.875

These pairs show strong correlation and will be investigated for multicollinearity, especially for Logistic Regression.

### Group Mean Comparison

| Feature | Normal | Failure |
|---|---:|---:|
| Air temperature | 299.974 | 300.886 |
| Process temperature | 309.996 | 310.290 |
| Rotational speed | 1540.260 | 1496.487 |
| Torque | 39.630 | 50.168 |
| Tool wear | 106.694 | 143.782 |

Failure records have higher average Torque and Tool wear.
These are associations, not evidence of causation.

## 4. Categorical EDA Findings

### Machine Type Distribution

| Type | Machines | Percentage |
|---|---:|---:|
| H | 1003 | 10.03% |
| L | 6000 | 60.00% |
| M | 2997 | 29.97% |

### Failure Rate by Type

| Type | Total | Failures | Failure Rate |
|---|---:|---:|---:|
| H | 1003 | 21 | 2.094% |
| L | 6000 | 235 | 3.917% |
| M | 2997 | 83 | 2.769% |

### Statistical Association Test

- Test: Chi-square test of independence
- Chi-square statistic: 13.7517
- Degrees of freedom: 2
- P-value: 0.001032
- Cramer's V: 0.0371

Interpretation:
There is statistical evidence of an association between Machine Type and Machine Failure.
However, Cramer's V indicates a very weak association.
Statistical significance does not imply strong predictive value or causation.

## 5. Data Leakage and Identifier Rules

Exclude these columns from primary model predictors:

- UDI: record identifier
- Product ID: product identifier
- TWF: failure-mode label
- HDF: failure-mode label
- PWF: failure-mode label
- OSF: failure-mode label
- RNF: failure-mode label

Primary target:
- Machine failure

Failure-mode columns must not be used as predictors because they can reveal target-related failure information.

## 6. Label Integrity Findings

Failure-mode positive counts:
- TWF: 46
- HDF: 115
- PWF: 95
- OSF: 98
- RNF: 19

Failure-mode combinations:
- Zero positive modes: 9652 records
- One positive mode: 324 records
- Two positive modes: 23 records
- Three positive modes: 1 record

Label inconsistencies:
- Failure mode positive while Machine failure = 0: 18 records
- Machine failure = 1 with no positive failure mode: 9 records
- Multiple failure modes: 24 records

Decision:
Preserve all original records and labels.
Do not silently delete or modify inconsistent records.
Use Machine failure as the primary target.

## 7. Engineering Decisions

| Area | Decision |
|---|---|
| Machine Type | Retain as candidate predictor |
| Type encoding | One-Hot Encoding |
| Sensor features | Retain as initial candidates |
| Rotational speed | Investigate skewness and extreme values |
| Correlated features | Test multicollinearity for Logistic Regression |
| Outliers | Do not remove without investigation |
| Failure-mode columns | Exclude from primary predictors |
| Identifiers | Exclude from primary predictors |
| Feature selection | Not performed yet |
| Target imbalance | Address during model development |
| Label inconsistencies | Preserve and document |

## 8. Current Evaluation Strategy

Primary metrics:
- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- Confusion Matrix

Also investigate:
- False Negative cost
- False Positive cost
- Per-class performance
- Threshold selection

Accuracy must not be used as the only model-selection criterion.

## 9. Pending Work

1. Final data integrity audit.
2. Investigate rotational-speed distribution and outliers.
3. Finalize preprocessing design.
4. Build reproducible preprocessing pipeline.
5. Validate model-ready dataset.
6. Only then begin model training.

## 10. Important Limitation

All current findings describe patterns in the UCI AI4I 2020 synthetic dataset.
They do not establish causal relationships or guarantee performance in real industrial environments.
