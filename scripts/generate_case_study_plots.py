from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "case_study" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#101318"
PANEL = "#1A2028"
CYAN = "#35D5E8"
TEAL = "#18B6A0"
AMBER = "#F0A94B"
RED = "#E56B6F"
WHITE = "#E8EDF2"
MUTED = "#9AA7B5"

def style(title, subtitle=""):
    fig, ax = plt.subplots(figsize=(12, 7), facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.set_title(title, color="white", fontsize=18,
                 fontweight="bold", pad=25)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes,
                color=MUTED, fontsize=10)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#39434D", alpha=.4, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#39434D")
    return fig, ax

def save(fig, filename):
    fig.text(.99, .015, "FORGE | ENGINEERING ANALYSIS",
             ha="right", color="#718096", fontsize=8)
    fig.tight_layout(rect=[0, .04, 1, 1])
    path = OUT / filename
    fig.savefig(path, dpi=300, bbox_inches="tight",
                facecolor=BG)
    plt.close(fig)
    print("Created:", path)

# 02 — Final test confusion matrix
data = json.loads((REPORTS / "experiments/final_test_evaluation.json").read_text())
cm = np.array(data["confusion_matrix"])

fig, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
ax.set_facecolor(PANEL)
im = ax.imshow(cm, cmap="Blues")
ax.set_title("FINAL TEST CONFUSION MATRIX",
             color="white", fontsize=17, fontweight="bold", pad=22)
ax.set_xticks([0, 1], ["Predicted Normal", "Predicted Failure"])
ax.set_yticks([0, 1], ["Actual Normal", "Actual Failure"])
ax.tick_params(colors=WHITE, labelsize=10)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]:,}",
                ha="center", va="center",
                color="white", fontsize=19, fontweight="bold")
ax.set_xlabel("Predicted Class", color=MUTED)
ax.set_ylabel("Actual Class", color=MUTED)
save(fig, "02_final_test_confusion_matrix.png")

# 03 — Optimized validation threshold comparison
df = pd.read_csv(REPORTS / "experiments/optimized_threshold_comparison.csv")
metrics = ["precision", "recall", "f1"]
fig, ax = style(
    "OPTIMIZED THRESHOLD COMPARISON",
    "Validation split | Model-specific selected thresholds"
)
x = np.arange(len(df))
width = .23
colors = [CYAN, TEAL, AMBER]
for i, metric in enumerate(metrics):
    bars = ax.bar(x + (i-1)*width, df[metric], width,
                  label=metric.upper(), color=colors[i], zorder=3)
    ax.bar_label(bars, fmt="%.2f", padding=3,
                 color=WHITE, fontsize=9)
ax.set_xticks(x, df["model"])
ax.set_ylim(0, 1.12)
ax.legend(facecolor=PANEL, labelcolor=WHITE, edgecolor="#39434D")
save(fig, "03_optimized_threshold_comparison.png")

# 04 — Global SHAP feature importance
df = pd.read_csv(REPORTS / "explainability/global_feature_importance.csv")
df = df.sort_values("mean_absolute_shap")
fig, ax = style(
    "GLOBAL FEATURE IMPORTANCE",
    "Mean absolute SHAP value | Global model explanations"
)
bars = ax.barh(df["feature"], df["mean_absolute_shap"],
               color=CYAN, zorder=3)
ax.bar_label(bars, fmt="%.4f", padding=4,
             color=WHITE, fontsize=9)
ax.tick_params(axis="y", labelsize=9)
ax.set_xlabel("Mean Absolute SHAP Value", color=MUTED)
save(fig, "04_global_shap_feature_importance.png")

# 05 — Feature drift
data = json.loads((REPORTS / "monitoring/latest_drift_report.json").read_text())
features = data["feature_results"]
names = [x["feature"] for x in features]
scores = [x["drift_score"] for x in features]
threshold = data["drift_threshold"]

fig, ax = style(
    "FEATURE DRIFT MONITORING",
    f"Reference: {data['reference_records']} training records | "
    f"Current batch: {data['current_records']} records"
)
bars = ax.barh(names, scores,
               color=[RED if s >= threshold else TEAL for s in scores],
               zorder=3)
ax.axvline(threshold, color=AMBER, linestyle="--",
           linewidth=2, label=f"Drift threshold = {threshold}")
ax.bar_label(bars, fmt="%.4f", padding=4,
             color=WHITE, fontsize=9)
ax.set_xlabel("Drift Score", color=MUTED)
ax.legend(facecolor=PANEL, labelcolor=WHITE, edgecolor="#39434D")
save(fig, "05_feature_drift_analysis.png")

# 06 — Validation error analysis
data = json.loads((REPORTS / "error_analysis/error_summary.json").read_text())
labels = ["False Positives", "False Negatives"]
values = [data["false_positives"], data["false_negatives"]]
fig, ax = style(
    "VALIDATION ERROR ANALYSIS",
    f"Validation split | Threshold = {data['threshold']} | "
    f"Records = {data['total_records']}"
)
bars = ax.bar(labels, values, color=[AMBER, RED], width=.5, zorder=3)
ax.bar_label(bars, padding=5, color=WHITE,
             fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Records", color=MUTED)
ax.set_ylim(0, max(values) * 1.3)
save(fig, "06_validation_error_analysis.png")

# 07 — Individual sensor sensitivity
path = REPORTS / "robustness/individual_sensor_sensitivity.csv"
df = pd.read_csv(path)
print("\nSensor sensitivity columns:", list(df.columns))
print("Rows:", len(df))

# Detect a numeric sensor and numeric measurement column.
numeric = df.select_dtypes(include="number").columns.tolist()
if len(numeric) >= 2:
    feature_col = df.columns[0]
    value_col = numeric[-1]
    fig, ax = style(
        "INDIVIDUAL SENSOR SENSITIVITY",
        f"Source: {path.name} | Raw reported values"
    )
    ax.bar(df[feature_col].astype(str), df[value_col],
           color=CYAN, zorder=3)
    ax.tick_params(axis="x", rotation=25, labelsize=9)
    ax.set_ylabel(value_col, color=MUTED)
    save(fig, "07_sensor_sensitivity.png")
else:
    print("Skipped sensor sensitivity plot: numeric columns not detected.")

print("\nPlot generation completed.")
