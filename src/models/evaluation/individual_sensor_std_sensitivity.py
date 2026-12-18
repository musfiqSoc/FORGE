import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
THRESHOLD = 0.23
PERTURBATION_LEVELS = [-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0]

TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALID_PATH = ROOT / "data/processed/splits/validation.csv"
CONFIG_PATH = ROOT / "configs/feature_config.json"

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"

OUTPUT_DIR = ROOT / "reports/robustness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(TRAIN_PATH)
valid = pd.read_csv(VALID_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as file:
    config = json.load(file)

numeric_features = config["numerical_features"]
target = config["target"]

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

X_valid = valid.drop(columns=[target]).copy()
X_train = train.drop(columns=[target]).copy()

baseline_probabilities = model.predict_proba(
    preprocessor.transform(X_valid)
)[:, 1]

baseline_predictions = (baseline_probabilities >= THRESHOLD).astype(int)

results = []

for feature in numeric_features:
    train_std = float(X_train[feature].std(ddof=0))
    train_min = float(X_train[feature].min())
    train_max = float(X_train[feature].max())

    if not np.isfinite(train_std) or train_std <= 0:
        raise ValueError(f"Invalid training standard deviation: {feature}")

    original_values = X_valid[feature].to_numpy(dtype=float)

    for level in PERTURBATION_LEVELS:
        delta = level * train_std
        raw_values = original_values + delta

        perturbed_values = np.maximum(raw_values, 0)
        clipped_count = int(np.sum(raw_values < 0))

        X_perturbed = X_valid.copy()
        X_perturbed[feature] = perturbed_values

        probabilities = model.predict_proba(
            preprocessor.transform(X_perturbed)
        )[:, 1]

        predictions = (probabilities >= THRESHOLD).astype(int)

        flips = predictions != baseline_predictions

        results.append({
            "feature": feature,
            "perturbation_sigma": level,
            "absolute_delta": delta,
            "training_std": train_std,
            "prediction_flips": int(flips.sum()),
            "flip_rate": float(flips.mean()),
            "normal_to_failure": int(
                np.sum((baseline_predictions == 0) & (predictions == 1))
            ),
            "failure_to_normal": int(
                np.sum((baseline_predictions == 1) & (predictions == 0))
            ),
            "mean_probability": float(probabilities.mean()),
            "mean_absolute_probability_shift": float(
                np.abs(probabilities - baseline_probabilities).mean()
            ),
            "max_absolute_probability_shift": float(
                np.abs(probabilities - baseline_probabilities).max()
            ),
            "clipped_value_count": clipped_count,
            "below_training_range": int(np.sum(perturbed_values < train_min)),
            "above_training_range": int(np.sum(perturbed_values > train_max)),
            "perturbed_min": float(perturbed_values.min()),
            "perturbed_max": float(perturbed_values.max()),
        })

results_df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "individual_sensor_std_sensitivity.csv"
results_df.to_csv(csv_path, index=False)

summary = {
    "model": "Random Forest",
    "split": "validation",
    "records": len(X_valid),
    "threshold": THRESHOLD,
    "baseline_predicted_failures": int(baseline_predictions.sum()),
    "baseline_mean_probability": float(baseline_probabilities.mean()),
    "method": "Training-standard-deviation-based additive perturbation",
    "standard_deviation": "Population standard deviation (ddof=0), training split only",
    "perturbation_levels_sigma": PERTURBATION_LEVELS,
    "nonnegative_clipping": True,
    "model_retrained": False,
    "threshold_changed": False,
    "test_split_accessed": False,
    "experiments": len(results_df),
    "output": str(csv_path.relative_to(ROOT)),
}

summary_path = OUTPUT_DIR / "individual_sensor_std_sensitivity_summary.json"
with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("===== FORGE STANDARD-DEVIATION SENSITIVITY =====")
print(f"Validation records: {len(X_valid)}")
print(f"Features tested: {len(numeric_features)}")
print(f"Perturbation levels: {len(PERTURBATION_LEVELS)}")
print(f"Total experiments: {len(results_df)}")
print(f"Baseline predicted failures: {baseline_predictions.sum()}")
print("\n===== RESULTS =====")

display_columns = [
    "feature",
    "perturbation_sigma",
    "prediction_flips",
    "flip_rate",
    "mean_absolute_probability_shift",
    "clipped_value_count",
]

print(results_df[display_columns].to_string(index=False))
print(f"\nCSV: {csv_path}")
print(f"SUMMARY: {summary_path}")
print("\nSTATUS: PASS")
