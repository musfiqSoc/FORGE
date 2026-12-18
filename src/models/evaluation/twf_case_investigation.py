from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

ROOT = Path(__file__).resolve().parents[3]

df = pd.read_csv(ROOT / "data/processed/splits/validation.csv")

with open(ROOT / "configs/feature_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]
modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]

model = joblib.load(ROOT / "artifacts/models/random_forest_baseline.joblib")
preprocessor = joblib.load(ROOT / "artifacts/preprocessors/tree_preprocessor.joblib")

X = df[features]
y = df["Machine failure"].to_numpy()

prob = model.predict_proba(preprocessor.transform(X))[:, 1]
pred = (prob >= 0.23).astype(int)

result = df[features + ["Machine failure"] + modes].copy()
result["failure_probability"] = prob
result["predicted"] = pred
result["error_type"] = np.where(
    (y == 1) & (pred == 0), "False Negative",
    np.where((y == 1) & (pred == 1), "True Positive", "Non-Failure")
)

twf_cases = result[result["TWF"] == 1].copy()

out = ROOT / "reports/error_analysis/twf_case_investigation.csv"
twf_cases.to_csv(out, index=False)

print("===== TWF CASE INVESTIGATION =====")
print(twf_cases.to_string(index=False))
print("\nTWF records:", len(twf_cases))
print("TWF missed:", int((twf_cases["error_type"] == "False Negative").sum()))
print("REPORT:", out)
print("STATUS: PASS")
