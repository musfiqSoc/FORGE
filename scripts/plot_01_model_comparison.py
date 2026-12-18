import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "experiments" / "baseline_model_comparison.csv"
OUTPUT = ROOT / "case_study" / "plots" / "01_model_performance_comparison.png"

df = pd.read_csv(SOURCE)
metrics = ["PR_AUC", "Precision", "Recall", "F1", "ROC_AUC"]

colors = ["#35D5E8", "#18B6A0", "#F0A94B"]
fig, ax = plt.subplots(figsize=(13, 7), facecolor="#101318")
ax.set_facecolor("#101318")

x = np.arange(len(metrics))
width = 0.23

for i, (_, row) in enumerate(df.iterrows()):
    values = row[metrics].astype(float).values
    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=row["model"],
        color=colors[i],
        zorder=3
    )
    ax.bar_label(
        bars,
        labels=[f"{v:.2f}" for v in values],
        padding=4,
        fontsize=8,
        color="#E8EDF2"
    )

ax.set_title(
    "VALIDATION MODEL PERFORMANCE",
    color="white", fontsize=19, fontweight="bold", pad=24
)
ax.text(
    0, 1.02,
    "Baseline comparison | Validation split | Threshold = 0.50",
    transform=ax.transAxes, color="#9AA7B5", fontsize=10
)

ax.set_xticks(x)
ax.set_xticklabels(
    ["PR-AUC", "Precision", "Recall", "F1", "ROC-AUC"],
    color="#DCE4EC", fontsize=10
)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", color="#9AA7B5")
ax.tick_params(axis="y", colors="#9AA7B5")
ax.grid(axis="y", color="#39434D", alpha=0.5, zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#39434D")

legend = ax.legend(
    facecolor="#1A2028", edgecolor="#39434D",
    labelcolor="white", framealpha=1, ncol=3,
    loc="upper center", bbox_to_anchor=(0.5, -0.12)
)

fig.text(
    0.99, 0.015, "FORGE | MODEL EVALUATION",
    ha="right", color="#718096", fontsize=8
)

plt.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

print(f"Created: {OUTPUT}")
