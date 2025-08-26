"""Search Random Forest settings with cross-validation on the training bookings only."""
import argparse

import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold

from dataset import load_bookings
from model import build_model
from train import split_bookings

SEARCH_SPACE = {
    "forest__max_features": ["sqrt", 0.3, 0.5, 0.8],
    "forest__min_samples_leaf": [1, 2, 3, 5, 10],
    "forest__max_depth": [None, 15, 25],
    "forest__criterion": ["gini", "entropy"],
    "forest__class_weight": [None, "balanced"],
}
METRICS = ["accuracy", "f1", "roc_auc"]


def show(name, search, top=1):
    results = pd.DataFrame(search.cv_results_).sort_values("mean_test_accuracy", ascending=False)
    for _, row in results.head(top).iterrows():
        scores = " ".join(f"{m}={row[f'mean_test_{m}']:.4f}" for m in METRICS)
        settings = {key.removeprefix("forest__"): value for key, value in row["params"].items()}
        print(f"{name}: {scores} (accuracy sd {row['std_test_accuracy']:.4f}) {settings}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/Hotel Reservations.csv")
    p.add_argument("--train-size", type=int, default=25000)
    p.add_argument("--trials", type=int, default=30)
    args = p.parse_args()

    features, labels = load_bookings(args.data)
    x_train, _, y_train, _ = split_bookings(features, labels, args.train_size)
    # Identical bookings stay in one fold, as they do in the train/test split.
    groups = x_train.groupby(list(x_train.columns), sort=False, dropna=False).ngroup()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                 .split(x_train, y_train, groups))

    model = build_model(n_estimators=100, n_jobs=1)
    options = {"cv": folds, "scoring": METRICS, "refit": False, "n_jobs": -2}
    show("untuned", GridSearchCV(model, {"forest__criterion": ["gini"]}, **options)
         .fit(x_train, y_train))
    show("tuned", RandomizedSearchCV(model, SEARCH_SPACE, n_iter=args.trials, random_state=42,
                                     **options).fit(x_train, y_train), top=5)


if __name__ == "__main__":
    main()
