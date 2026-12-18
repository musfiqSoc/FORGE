import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "feature_config.json"

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as file:
    CONFIG = json.load(file)

NUMERIC_FEATURES = CONFIG["numerical_features"]
CATEGORICAL_FEATURES = CONFIG["categorical_features"]


def calculate_psi(reference, current, bins=10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Reference and current data must be non-empty")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts = np.histogram(reference, bins=edges)[0]
    current_counts = np.histogram(current, bins=edges)[0]

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    epsilon = 1e-6
    reference_pct = np.clip(reference_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    return float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )


def calculate_categorical_drift(reference, current):
    reference = pd.Series(reference).astype(str)
    current = pd.Series(current).astype(str)

    if reference.empty or current.empty:
        raise ValueError("Reference and current data must be non-empty")

    categories = sorted(set(reference.unique()) | set(current.unique()))

    reference_pct = reference.value_counts(normalize=True).reindex(
        categories, fill_value=0
    )
    current_pct = current.value_counts(normalize=True).reindex(
        categories, fill_value=0
    )

    epsilon = 1e-6
    ref = np.clip(reference_pct.to_numpy(), epsilon, None)
    cur = np.clip(current_pct.to_numpy(), epsilon, None)

    return float(np.sum((cur - ref) * np.log(cur / ref)))


def detect_data_drift(reference_df, current_df):
    results = []

    for feature in NUMERIC_FEATURES:
        if feature not in reference_df or feature not in current_df:
            raise ValueError(f"Missing numeric feature: {feature}")

        psi = calculate_psi(reference_df[feature], current_df[feature])

        results.append({
            "feature": feature,
            "feature_type": "numeric",
            "drift_score": psi,
            "drift_detected": psi >= 0.20,
            "status": (
                "significant_drift"
                if psi >= 0.20
                else "no_significant_drift"
            ),
        })

    for feature in CATEGORICAL_FEATURES:
        if feature not in reference_df or feature not in current_df:
            raise ValueError(f"Missing categorical feature: {feature}")

        psi = calculate_categorical_drift(
            reference_df[feature], current_df[feature]
        )

        results.append({
            "feature": feature,
            "feature_type": "categorical",
            "drift_score": psi,
            "drift_detected": psi >= 0.20,
            "status": (
                "significant_drift"
                if psi >= 0.20
                else "no_significant_drift"
            ),
        })

    return pd.DataFrame(results)
