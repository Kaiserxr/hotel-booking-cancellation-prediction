"""One-hot encoding and Random Forest in a single pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from dataset import CATEGORICAL

# Chosen by tune.py using cross-validation on the training bookings.
TUNED = {"criterion": "entropy", "max_depth": 15, "max_features": 0.3, "min_samples_leaf": 2}


def build_model(**forest_settings):
    encode = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough")
    settings = {"n_estimators": 300, "random_state": 42, "n_jobs": -1, **forest_settings}
    return Pipeline([("encode", encode), ("forest", RandomForestClassifier(**settings))])
