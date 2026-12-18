from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

files = {
    "Logistic Regression (Default)": "logistic_threshold_analysis.csv",
    "Logistic Regression (Weighted)": "logistic_weighted_threshold_analysis.csv",
    "Random Forest (Default)": "random_forest_threshold_analysis.csv",
    "Random Forest (Weighted)": "random_forest_weighted_threshold_analysis.csv",
    "XGBoost (Default)": "xgboost_threshold_analysis.csv",
    "XGBoost (Weighted)": "xgboost_weighted_threshold_analysis.csv",
}

REPORT_DIR = ROOT / "reports/experiments"
MIN_RECALL = 0.70

all_candidates = []

for model_name, filename in files.items():
    path = REPORT_DIR / filename
    df = pd.read_csv(path)

    required = {
        "threshold", "precision", "recall", "f1",
        "TP", "FP", "FN", "TN"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{filename} missing columns: {missing}")

    eligible = df[df["recall"] >= MIN_RECALL].copy()
    eligible["model"] = model_name

    if eligible.empty:
        print(f"\n{model_name}: NO CANDIDATE meets recall >= {MIN_RECALL:.0%}")
        continue

    all_candidates.append(eligible)

    best = eligible.sort_values(
        ["f1", "precision", "recall"],
        ascending=False
    ).iloc[0]

    print(f"\n===== {model_name} =====")
    print(
        eligible.sort_values(
            ["f1", "precision", "recall"],
            ascending=False
        ).head(5).to_string(index=False)
    )

    print(
        "\nBEST:",
        f"threshold={best['threshold']:.2f}",
        f"precision={best['precision']:.4f}",
        f"recall={best['recall']:.4f}",
        f"f1={best['f1']:.4f}",
        f"FP={int(best['FP'])}",
        f"FN={int(best['FN'])}",
    )

if not all_candidates:
    raise RuntimeError("No model meets the minimum recall target.")

combined = pd.concat(all_candidates, ignore_index=True)

combined = combined.sort_values(
    ["f1", "precision", "recall"],
    ascending=False
)

output = REPORT_DIR / "recall_constrained_candidates.csv"
combined.to_csv(output, index=False)

print("\n===== OVERALL RANKING: RECALL >= 70% =====")
print(
    combined[
        ["model", "threshold", "precision", "recall",
         "f1", "TP", "FP", "FN", "TN"]
    ].groupby("model", group_keys=False)
    .apply(
        lambda x: x.sort_values(
            ["f1", "precision", "recall"],
            ascending=False
        ).head(1),
        include_groups=False
    ).to_string(index=False)
)

print("\nFULL CANDIDATE REPORT:", output)

