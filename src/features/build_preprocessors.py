from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]

config = json.loads(
    (ROOT / "configs/feature_config.json").read_text(encoding="utf-8-sig")
)

num_features = config["numerical_features"]
cat_features = config["categorical_features"]

train_path = ROOT / "data/processed/splits/train.csv"
train_df = pd.read_csv(train_path)

X_train = train_df[num_features + cat_features]

# Numerical pipeline
numeric_scaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

numeric_unscaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical pipeline
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Logistic Regression preprocessing
lr_preprocessor = ColumnTransformer([
    ("numeric", numeric_scaled, num_features),
    ("categorical", categorical_pipeline, cat_features)
])

# Tree-based model preprocessing
tree_preprocessor = ColumnTransformer([
    ("numeric", numeric_unscaled, num_features),
    ("categorical", categorical_pipeline, cat_features)
])

# Fit ONLY on training data
lr_preprocessor.fit(X_train)
tree_preprocessor.fit(X_train)

artifact_dir = ROOT / "artifacts/preprocessors"
artifact_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    lr_preprocessor,
    artifact_dir / "logistic_preprocessor.joblib"
)

joblib.dump(
    tree_preprocessor,
    artifact_dir / "tree_preprocessor.joblib"
)

print("PREPROCESSORS CREATED")
print("LR features:", len(lr_preprocessor.get_feature_names_out()))
print("Tree features:", len(tree_preprocessor.get_feature_names_out()))
print("Training records used:", len(X_train))
print("Artifacts:", artifact_dir)

