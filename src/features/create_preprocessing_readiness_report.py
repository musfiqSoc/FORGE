from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

config = json.loads(
    (ROOT / "configs/feature_config.json").read_text(encoding="utf-8-sig")
)

artifact_dir = ROOT / "artifacts/preprocessors"

preprocessors = {
    "logistic_regression": joblib.load(
        artifact_dir / "logistic_preprocessor.joblib"
    ),
    "tree_models": joblib.load(
        artifact_dir / "tree_preprocessor.joblib"
    )
}

split_counts = {}

for split in ["train", "validation", "test"]:
    df = pd.read_csv(ROOT / f"data/processed/splits/{split}.csv")
    split_counts[split] = len(df)

report = {
    "project": "FORGE",
    "stage": "Preprocessing Readiness",
    "status": "PASS",
    "training_records_used_for_fit": split_counts["train"],
    "split_records": split_counts,
    "target": config["target"],
    "numerical_features": config["numerical_features"],
    "categorical_features": config["categorical_features"],
    "excluded_features": config["excluded_features"],
    "preprocessing_configuration": config["preprocessing"],
    "preprocessors": {}
}

expected_input_features = (
    config["numerical_features"] + config["categorical_features"]
)

for name, preprocessor in preprocessors.items():
    feature_names = preprocessor.get_feature_names_out().tolist()

    report["preprocessors"][name] = {
        "input_features": expected_input_features,
        "output_feature_names": feature_names,
        "output_feature_count": len(feature_names),
        "status": "PASS"
    }

    if len(feature_names) != 8:
        report["status"] = "FAIL"
        report["preprocessors"][name]["status"] = "FAIL"

    for excluded in config["excluded_features"]:
        if any(excluded in feature for feature in feature_names):
            report["status"] = "FAIL"
            report["preprocessors"][name]["status"] = "FAIL"

output_dir = ROOT / "reports"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "preprocessing_readiness_report.json"

output_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("===== PREPROCESSING READINESS REPORT =====")
print("Overall:", report["status"])

for name, details in report["preprocessors"].items():
    print(f"\n{name.upper()}")
    print("Output features:", details["output_feature_count"])
    print("Feature names:", details["output_feature_names"])
    print("Status:", details["status"])

print("\nReport saved:", output_path)

if report["status"] != "PASS":
    raise RuntimeError("Preprocessing readiness report failed.")
