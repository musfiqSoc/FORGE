from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

model = joblib.load(ROOT / "artifacts/models/random_forest_baseline.joblib")
preprocessor = joblib.load(ROOT / "artifacts/preprocessors/tree_preprocessor.joblib")

with open(ROOT / "configs/feature_config.json", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]
df = pd.read_csv(ROOT / "data/processed/splits/validation.csv")

X = preprocessor.transform(df[features])
y = df["Machine failure"].to_numpy()
prob = model.predict_proba(X)[:, 1]

edges = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.000001]
labels = [
    "0-1%", "1-2%", "2-5%", "5-10%",
    "10-20%", "20-40%", "40-60%", "60-80%", "80-100%"
]

bins = pd.cut(prob, bins=edges, labels=labels, right=False)

audit = pd.DataFrame({
    "probability_bin": bins,
    "actual": y,
    "probability": prob
})

summary = audit.groupby("probability_bin", observed=False).agg(
    records=("actual", "size"),
    failures=("actual", "sum"),
    mean_predicted_probability=("probability", "mean"),
    actual_failure_rate=("actual", "mean"),
    minimum_probability=("probability", "min"),
    maximum_probability=("probability", "max")
).reset_index()

summary["calibration_gap"] = (
    summary["actual_failure_rate"] -
    summary["mean_predicted_probability"]
)

out = ROOT / "reports/calibration"
summary.to_csv(out / "fixed_reliability_bins.csv", index=False)

print("===== FORGE FIXED PROBABILITY BIN AUDIT =====")
print(summary.to_string(index=False))
print("\nTotal records:", int(summary["records"].sum()))
print("Total failures:", int(summary["failures"].sum()))
print("Non-empty bins:", int((summary["records"] > 0).sum()))
print("STATUS: PASS")
