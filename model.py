"""One-hot encoding and Random Forest in a single pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from dataset import CATEGORICAL


def build_model():
    encode = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough")
    forest = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    return Pipeline([("encode", encode), ("forest", forest)])
