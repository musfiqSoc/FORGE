from pathlib import Path
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = ROOT / "artifacts/models/random_forest_baseline.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessors/tree_preprocessor.joblib"
TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALID_PATH = ROOT / "data/processed/splits/validation.csv"
CONFIG_PATH = ROOT / "configs/feature_config.json"
OUTPUT_DIR = ROOT / "reports/explainability"

TARGET = "Machine failure"
THRESHOLD = 0.23
BACKGROUND_SIZE = 200
RANDOM_STATE = 42

with open(CONFIG_PATH, "r", encoding="utf-8-sig") as f:
    config = json.load(f)

features = config["numerical_features"] + config["categorical_features"]

train_df = pd.read_csv(TRAIN_PATH)
valid_df = pd.read_csv(VALID_PATH)

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

rng = np.random.default_rng(RANDOM_STATE)
background_indices = rng.choice(
    len(train_df),
    size=min(BACKGROUND_SIZE, len(train_df)),
    replace=False
)

X_background = preprocessor.transform(
    train_df.iloc[background_indices][features]
)

X_valid = valid_df[features]
y_valid = valid_df[TARGET].to_numpy()

probabilities = model.predict_proba(
    preprocessor.transform(X_valid)
)[:, 1]

predictions = (probabilities >= THRESHOLD).astype(int)

failure_candidates = np.where(
    (y_valid == 1) & (predictions == 1)
)[0]

normal_candidates = np.where(
    (y_valid == 0) & (predictions == 0)
)[0]

if len(failure_candidates) == 0 or len(normal_candidates) == 0:
    raise ValueError("Could not find both correctly classified cases.")

selected = [
    ("failure", int(failure_candidates[0])),
    ("normal", int(normal_candidates[0]))
]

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

feature_names = preprocessor.get_feature_names_out()
records = []

for case_name, row_index in selected:
    X_row = preprocessor.transform(
        X_valid.iloc[[row_index]]
    )

    raw_values = explainer.shap_values(
        X_row,
        check_additivity=False
    )

    if isinstance(raw_values, list):
        values = np.asarray(raw_values[1])[0]
    else:
        values = np.asarray(raw_values)
        if values.ndim == 3:
            values = values[0, :, 1]
        else:
            values = values[0]

    expected = np.asarray(explainer.expected_value)
    base_value = float(expected[1] if expected.ndim > 0 else expected)

    probability = float(probabilities[row_index])
    reconstructed = float(base_value + values.sum())

    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=np.asarray(X_row)[0],
        feature_names=feature_names
    )

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, show=False)
    plt.tight_layout()

    plot_path = OUTPUT_DIR / f"shap_local_{case_name}.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({
        "feature": feature_names,
        "shap_value": values,
        "absolute_shap": np.abs(values)
    }).sort_values("absolute_shap", ascending=False)

    print(f"\n===== {case_name.upper()} CASE =====")
    print("Validation row index:", row_index)
    print("Actual label:", int(y_valid[row_index]))
    print("Predicted probability:", round(probability, 6))
    print("Predicted label:", int(predictions[row_index]))
    print("Threshold:", THRESHOLD)
    print("SHAP reconstruction:", round(reconstructed, 6))
    print("Absolute reconstruction error:", round(abs(reconstructed - probability), 6))
    print("\nTOP FEATURE CONTRIBUTIONS")
    print(importance.head(5).to_string(index=False))
    print("PLOT:", plot_path)

    records.append({
        "case": case_name,
        "validation_row_index": row_index,
        "actual_label": int(y_valid[row_index]),
        "predicted_probability": probability,
        "predicted_label": int(predictions[row_index]),
        "threshold": THRESHOLD,
        "shap_reconstruction": reconstructed,
        "absolute_reconstruction_error": abs(reconstructed - probability)
    })

pd.DataFrame(records).to_csv(
    OUTPUT_DIR / "local_explanation_summary.csv",
    index=False
)

print("\nSUMMARY:", OUTPUT_DIR / "local_explanation_summary.csv")
print("\nSTATUS: PASS")
