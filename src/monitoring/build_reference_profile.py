import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

train = pd.read_csv(ROOT / "data/processed/splits/train.csv")

with open(ROOT / "configs/feature_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

profile = {
    "dataset": "UCI AI4I 2020",
    "reference_split": "train",
    "reference_records": len(train),
    "numeric_features": {},
    "categorical_features": {},
}

for feature in config["numerical_features"]:
    values = train[feature]
    profile["numeric_features"][feature] = {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "median": float(values.median()),
        "missing_count": int(values.isna().sum()),
    }

for feature in config["categorical_features"]:
    counts = train[feature].value_counts()
    profile["categorical_features"][feature] = {
        "counts": {str(k): int(v) for k, v in counts.items()},
        "proportions": {
            str(k): float(v) for k, v in train[feature].value_counts(normalize=True).items()
        },
        "missing_count": int(train[feature].isna().sum()),
    }

output = ROOT / "reports/monitoring/reference_profile.json"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as f:
    json.dump(profile, f, indent=4)

print("REFERENCE PROFILE CREATED")
print("Training records:", len(train))
print("Numeric features:", len(profile["numeric_features"]))
print("Categorical features:", len(profile["categorical_features"]))
print("Output:", output)
print("STATUS: PASS")
