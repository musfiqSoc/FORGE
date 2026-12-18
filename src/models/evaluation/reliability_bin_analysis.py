from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# Quantile bins; duplicate probability boundaries are dropped.
bin_ids = pd.qcut(prob, q=10, labels=False, duplicates="drop")

audit = pd.DataFrame({
    "bin": bin_ids,
    "actual": y,
    "probability": prob
})

summary = audit.groupby("bin", observed=True).agg(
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
summary.to_csv(out / "reliability_bins.csv", index=False)

plt.figure(figsize=(8, 6))
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
plt.plot(
    summary["mean_predicted_probability"],
    summary["actual_failure_rate"],
    marker="o",
    label="Random Forest"
)
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed failure rate")
plt.title("FORGE Reliability Diagram - Validation")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out / "reliability_diagram.png", dpi=160)
plt.close()

print("===== FORGE RELIABILITY BIN ANALYSIS =====")
print(summary.to_string(index=False))
print("\nTotal bins:", len(summary))
print("Total records:", int(summary["records"].sum()))
print("Total failures:", int(summary["failures"].sum()))
print("\nSaved: reports/calibration/reliability_bins.csv")
print("Saved: reports/calibration/reliability_diagram.png")
print("STATUS: PASS")
