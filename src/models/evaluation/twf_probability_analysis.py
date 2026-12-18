from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

source = ROOT / "reports/error_analysis/twf_case_investigation.csv"
df = pd.read_csv(source)

required = ["TWF", "HDF", "PWF", "OSF", "RNF"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing failure mode columns: {missing}")

probability_col = next(
    (c for c in ["failure_probability", "probability", "predicted_probability"]
     if c in df.columns),
    None
)

if probability_col is None:
    raise ValueError("Probability column not found in TWF investigation file.")

prob = pd.to_numeric(df[probability_col], errors="raise")

if not prob.between(0, 1).all():
    raise ValueError("Invalid probability values.")

df["probability_band"] = pd.cut(
    prob,
    bins=[-0.000001, 0.01, 0.05, 0.10, 0.20, 1.000001],
    labels=["0-1%", "1-5%", "5-10%", "10-20%", "20-100%"]
)

output = ROOT / "reports/calibration/twf_probability_analysis.csv"
df.to_csv(output, index=False)

print("===== TWF MISSED CASE PROBABILITY ANALYSIS =====")
print("TWF cases:", len(df))
print("Mean probability:", round(float(prob.mean()), 4))
print("Minimum probability:", round(float(prob.min()), 4))
print("Maximum probability:", round(float(prob.max()), 4))
print("\nProbability distribution:")
print(df["probability_band"].value_counts(sort=False).to_string())
print("\nSaved:", output)
print("STATUS: PASS")
