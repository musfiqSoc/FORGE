from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

path = ROOT / "reports/experiments/logistic_threshold_analysis.csv"
df = pd.read_csv(path)

print("===== TOP 10 THRESHOLDS BY F1 =====")
print(
    df.sort_values(
        ["f1", "recall", "precision"],
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n===== THRESHOLDS WITH RECALL >= 50% =====")
candidates = df[df["recall"] >= 0.50]

if candidates.empty:
    print("No qualifying threshold.")
else:
    print(
        candidates.sort_values(
            ["f1", "precision"],
            ascending=False
        ).head(10).to_string(index=False)
    )
