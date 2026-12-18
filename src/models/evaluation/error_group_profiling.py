from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

INPUT = ROOT / "reports/error_analysis"
OUTPUT = INPUT / "error_group_profile.csv"

df = pd.read_csv(INPUT / "false_negatives.csv")

# Reconstruct all validation predictions using the saved audit outputs
# The complete prediction-level dataset is generated from the original validation split.
import json
import joblib
import numpy as np

VALID = ROOT / "data/processed/splits/validation.csv"
MODEL = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"

with open(ROOT / "configs/feature_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]
data = pd.read_csv(VALID)

model = joblib.load(MODEL)
preprocessor = joblib.load(PREPROCESSOR)

X = data[features]
y = data["Machine failure"].to_numpy()

prob = model.predict_proba(preprocessor.transform(X))[:, 1]
pred = (prob >= 0.23).astype(int)

groups = {
    "True Positive": (y == 1) & (pred == 1),
    "False Negative": (y == 1) & (pred == 0),
    "False Positive": (y == 0) & (pred == 1),
    "True Negative": (y == 0) & (pred == 0),
}

numeric_features = config["numerical_features"]
rows = []

for group_name, mask in groups.items():
    subset = data.loc[mask, numeric_features]

    for feature in numeric_features:
        values = subset[feature]

        rows.append({
            "group": group_name,
            "feature": feature,
            "count": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max())
        })

profile = pd.DataFrame(rows)
profile.to_csv(OUTPUT, index=False)

print("===== ERROR GROUP PROFILE =====")
print(profile.to_string(index=False))

print("\nGROUP COUNTS:")
for name, mask in groups.items():
    print(f"{name}: {int(mask.sum())}")

print("\nREPORT:", OUTPUT)
print("STATUS: PASS")
