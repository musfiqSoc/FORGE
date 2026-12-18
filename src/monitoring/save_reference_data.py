import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

train = pd.read_csv(ROOT / "data/processed/splits/train.csv")

with open(ROOT / "configs/feature_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]
reference = train[features].copy()

output = ROOT / "reports/monitoring/reference_data.csv"
reference.to_csv(output, index=False)

check = pd.read_csv(output)

assert len(check) == 7000
assert list(check.columns) == features
assert not check.isna().any().any()

print("PASS: Exact training reference saved")
print("PASS: Records:", len(check))
print("PASS: Features:", len(check.columns))
print("PASS: No missing values")
print("FILE:", output)
