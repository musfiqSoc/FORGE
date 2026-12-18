from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[2]

required = [
    "artifacts/models/random_forest_baseline.joblib",
    "artifacts/preprocessors/tree_preprocessor.joblib",
    "reports/experiments/final_test_evaluation.json",
    "reports/experiments/baseline_model_comparison.csv",
    "reports/explainability/global_feature_importance.csv",
    "reports/error_analysis/error_summary.json",
    "reports/robustness/individual_sensor_std_sensitivity_summary.json",
    "reports/monitoring/reference_data.csv",
    "src/monitoring/prediction_logger.py",
    "src/monitoring/drift_detector.py",
    "src/monitoring/outcome_logger.py",
    "src/monitoring/performance_monitor.py",
    "src/monitoring/monitoring_runner.py",
    "src/api/main.py",
    "docs/modeling_protocol.md",
    "docs/final_model_evaluation.md",
    "docs/shap_explainability.md",
    "docs/error_analysis.md",
    "docs/robustness_analysis.md"
]

missing = []

for item in required:
    exists = (ROOT / item).is_file()
    print(f"{'PASS' if exists else 'FAIL'}: {item}")
    if not exists:
        missing.append(item)

if not missing:
    joblib.load(ROOT / "artifacts/models/random_forest_baseline.joblib")
    joblib.load(ROOT / "artifacts/preprocessors/tree_preprocessor.joblib")
    print("\nPASS: Final model and preprocessor load successfully")
    print("FINAL ARTIFACT AUDIT: PASS")
else:
    print(f"\nFINAL ARTIFACT AUDIT: FAIL ({len(missing)} missing)")
