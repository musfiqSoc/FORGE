from pathlib import Path
import json
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALID_PATH = ROOT / "data/processed/splits/validation.csv"
CONFIG_PATH = ROOT / "configs/feature_config.json"
OUTPUT_DIR = ROOT / "reports/explainability"

RANDOM_STATE = 42
BACKGROUND_SIZE = 200
EXPLANATION_SIZE = 300
TARGET = "Machine failure"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

numeric_features = config["numerical_features"]
categorical_features = config["categorical_features"]
features = numeric_features + categorical_features

train_df = pd.read_csv(TRAIN_PATH)
valid_df = pd.read_csv(VALID_PATH)

X_train = train_df[features]
X_valid = valid_df[features]

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

rng = np.random.default_rng(RANDOM_STATE)

background_indices = rng.choice(
    len(X_train),
    size=min(BACKGROUND_SIZE, len(X_train)),
    replace=False
)

explanation_indices = rng.choice(
    len(X_valid),
    size=min(EXPLANATION_SIZE, len(X_valid)),
    replace=False
)

X_background = preprocessor.transform(X_train.iloc[background_indices])
X_explain = preprocessor.transform(X_valid.iloc[explanation_indices])

feature_names = preprocessor.get_feature_names_out()

masker = shap.maskers.Independent(
    X_background,
    max_samples=len(X_background)
)

explainer = shap.TreeExplainer(
    model,
    data=masker,
    feature_perturbation="interventional",
    model_output="raw"
)
shap_values = explainer.shap_values(X_explain, check_additivity=False)

if isinstance(shap_values, list):
    values = shap_values[1]
else:
    values = np.asarray(shap_values)

if values.ndim == 3:
    values = values[:, :, 1]

if values.shape != (len(explanation_indices), len(feature_names)):
    raise ValueError(
        f"Unexpected SHAP shape: {values.shape}; "
        f"expected {(len(explanation_indices), len(feature_names))}"
    )

expected_value = np.asarray(explainer.expected_value)
base_value = expected_value[1] if expected_value.ndim > 0 else float(expected_value)
predicted_probability = model.predict_proba(X_explain)[:, 1]
reconstructed_probability = base_value + values.sum(axis=1)
max_additivity_error = np.max(
    np.abs(reconstructed_probability - predicted_probability)
)

print("Maximum SHAP reconstruction error:", round(float(max_additivity_error), 6))

importance = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": np.abs(values).mean(axis=0)
}).sort_values("mean_absolute_shap", ascending=False)

importance.to_csv(
    OUTPUT_DIR / "global_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))
shap.summary_plot(
    values,
    X_explain,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "shap_global_importance.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

plt.figure(figsize=(11, 7))
shap.summary_plot(
    values,
    X_explain,
    feature_names=feature_names,
    show=False
)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "shap_beeswarm.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()
print("===== FORGE SHAP GLOBAL EXPLAINABILITY =====")
print("Model: Random Forest")
print("Background samples:", len(background_indices))
print("Validation explanation samples:", len(explanation_indices))
print("Explained features:", len(feature_names))
print("\n===== GLOBAL FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))
print("\nCSV:", OUTPUT_DIR / "global_feature_importance.csv")
print("PLOT:", OUTPUT_DIR / "shap_global_importance.png")
print("BEESWARM:", OUTPUT_DIR / "shap_beeswarm.png")
print("\nSTATUS: PASS")



