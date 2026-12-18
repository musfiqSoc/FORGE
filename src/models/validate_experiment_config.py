from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
config_path = ROOT / "configs/experiment_config.json"

config = json.loads(config_path.read_text(encoding="utf-8-sig"))

checks = {
    "Project name": config["project"] == "FORGE",
    "Random state": config["random_state"] == 42,
    "All models enabled": all(
        model["enabled"] for model in config["models"].values()
    ),
    "Primary metric": config["evaluation"]["primary_metric"] == "average_precision",
    "Validation threshold selection": config["evaluation"]["threshold_selection_split"] == "validation",
    "Test reserved for final evaluation": config["evaluation"]["final_evaluation_split"] == "test",
    "SMOTE disabled": config["imbalance_strategy"]["smote"] is False,
}

print("===== EXPERIMENT CONFIG VALIDATION =====")

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

overall = all(checks.values())

print("\nOVERALL:", "PASS" if overall else "FAIL")

if not overall:
    raise RuntimeError("Experiment configuration validation failed.")
