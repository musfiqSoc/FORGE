from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

config = json.loads(
    (ROOT / "configs/feature_config.json").read_text(encoding="utf-8-sig")
)

num = config["numerical_features"]
cat = config["categorical_features"]
target = config["target"]

artifact_dir = ROOT / "artifacts/preprocessors"

preprocessors = {
    "Logistic Regression": joblib.load(
        artifact_dir / "logistic_preprocessor.joblib"
    ),
    "Tree Models": joblib.load(
        artifact_dir / "tree_preprocessor.joblib"
    )
}

splits = {}

for name in ["train", "validation", "test"]:
    df = pd.read_csv(ROOT / f"data/processed/splits/{name}.csv")
    X = df[num + cat]
    y = df[target]
    splits[name] = (X, y)

all_passed = True

for model_name, preprocessor in preprocessors.items():
    print(f"\n===== {model_name} =====")

    expected_features = None

    for split_name, (X, y) in splits.items():
        transformed = preprocessor.transform(X)

        values = (
            transformed.toarray()
            if hasattr(transformed, "toarray")
            else transformed
        )

        shape = values.shape
        finite = bool(np.isfinite(values).all())
        nan_count = int(np.isnan(values).sum())

        if expected_features is None:
            expected_features = shape[1]

        dimension_ok = shape[1] == expected_features
        passed = finite and dimension_ok and len(X) == len(y)

        all_passed = all_passed and passed

        print(f"\n{split_name.upper()}")
        print("Shape:", shape)
        print("All finite:", finite)
        print("NaN count:", nan_count)
        print("Records:", len(X))
        print("Feature dimension consistent:", dimension_ok)
        print("Status:", "PASS" if passed else "FAIL")

print("\n" + "=" * 45)
print("OVERALL:", "PASS" if all_passed else "FAIL")
print("=" * 45)

if not all_passed:
    raise RuntimeError("Preprocessing validation failed.")
