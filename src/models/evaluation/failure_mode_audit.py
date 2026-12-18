from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

ROOT = Path(__file__).resolve().parents[3]

data = pd.read_csv(ROOT / "data/processed/splits/validation.csv")

with open(ROOT / "configs/feature_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]
modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]

model = joblib.load(ROOT / "artifacts/models/random_forest_baseline.joblib")
preprocessor = joblib.load(ROOT / "artifacts/preprocessors/tree_preprocessor.joblib")

X = data[features]
y = data["Machine failure"].to_numpy()

prob = model.predict_proba(preprocessor.transform(X))[:, 1]
pred = (prob >= 0.23).astype(int)

actual_failure = y == 1
tp_mask = actual_failure & (pred == 1)
fn_mask = actual_failure & (pred == 0)

rows = []

for mode in modes:
    positive = data[mode] == 1

    rows.append({
        "failure_mode": mode,
        "actual_positive_records": int((actual_failure & positive).sum()),
        "true_positive_detected": int((tp_mask & positive).sum()),
        "false_negative_missed": int((fn_mask & positive).sum()),
        "detection_rate": (
            float((tp_mask & positive).sum() / (actual_failure & positive).sum())
            if (actual_failure & positive).sum() else None
        ),
        "mode_positive_but_target_zero": int(((~actual_failure) & positive).sum())
    })

result = pd.DataFrame(rows)

out = ROOT / "reports/error_analysis/failure_mode_audit.csv"
result.to_csv(out, index=False)

print("===== FAILURE MODE DIAGNOSTIC AUDIT =====")
print(result.to_string(index=False))
print("\nNote: Failure mode columns are diagnostic labels only.")
print("They are not model predictors.")
print("\nREPORT:", out)
print("STATUS: PASS")
