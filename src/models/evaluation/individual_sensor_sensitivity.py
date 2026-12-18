from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

MODEL = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
VALIDATION = ROOT / "data/processed/splits/validation.csv"
CONFIG = ROOT / "configs/feature_config.json"
OUTPUT = ROOT / "reports/robustness"

with open(CONFIG, encoding="utf-8-sig") as f:
    config = json.load(f)

numeric_features = config["numerical_features"]
categorical_features = config["categorical_features"]
features = numeric_features + categorical_features

df = pd.read_csv(VALIDATION)
model = joblib.load(MODEL)
preprocessor = joblib.load(PREPROCESSOR)

threshold = 0.23
X = df[features].copy()

baseline_prob = model.predict_proba(
    preprocessor.transform(X)
)[:, 1]

baseline_pred = (baseline_prob >= threshold).astype(int)

perturbations = [-0.10, -0.05, -0.01, 0.01, 0.05, 0.10]
results = []

for feature in numeric_features:
    original = X[feature].astype(float)

    for change in perturbations:
        modified = X.copy()
        modified[feature] = original * (1 + change)

        if (modified[feature] < 0).any():
            raise ValueError(f"Negative values generated for {feature}")

        new_prob = model.predict_proba(
            preprocessor.transform(modified)
        )[:, 1]

        new_pred = (new_prob >= threshold).astype(int)

        flipped = baseline_pred != new_pred

        results.append({
            "feature": feature,
            "perturbation_percent": change * 100,
            "records": len(df),
            "mean_probability": float(new_prob.mean()),
            "mean_absolute_probability_shift": float(
                np.abs(new_prob - baseline_prob).mean()
            ),
            "maximum_absolute_probability_shift": float(
                np.abs(new_prob - baseline_prob).max()
            ),
            "prediction_flips": int(flipped.sum()),
            "flip_rate": float(flipped.mean()),
            "normal_to_failure": int(
                ((baseline_pred == 0) & (new_pred == 1)).sum()
            ),
            "failure_to_normal": int(
                ((baseline_pred == 1) & (new_pred == 0)).sum()
            )
        })

result_df = pd.DataFrame(results)

OUTPUT.mkdir(parents=True, exist_ok=True)
result_df.to_csv(
    OUTPUT / "individual_sensor_sensitivity.csv",
    index=False
)

print("===== FORGE INDIVIDUAL SENSOR SENSITIVITY =====")
print(result_df.to_string(index=False))
print("\nTotal experiments:", len(result_df))
print("Total records per experiment:", len(df))
print("\nSaved: reports/robustness/individual_sensor_sensitivity.csv")
print("STATUS: PASS")
