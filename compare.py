"""Compare five algorithms on the same training and test bookings."""
import argparse

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from dataset import CATEGORICAL, load_bookings
from train import split_bookings


def one_hot():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def scaled_features():
    """kNN and SVM measure distances, so every feature needs a similar scale."""
    return make_column_transformer((one_hot(), CATEGORICAL), remainder=StandardScaler())


def yes_no_features():
    """Turn every feature into yes/no columns for Naive Bayes.

    Gaussian Naive Bayes scored below the majority class in cross-validation on
    the training bookings, because rare values do not follow a bell curve.
    """
    ranges = KBinsDiscretizer(10, encode="onehot-dense", strategy="quantile",
                              quantile_method="averaged_inverted_cdf")
    return make_column_transformer((ranges, ["lead_time", "avg_price_per_room"]),
                                   remainder=one_hot())


def build_models(jobs):
    """Every algorithm uses scikit-learn's default settings, so none is favored."""
    return {
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=jobs),
        "k-Nearest Neighbors": KNeighborsClassifier(n_jobs=jobs),
        "Naive Bayes": BernoulliNB(),
        "SVM": SVC(cache_size=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }


def compare(x_train, x_test, y_train, y_test, jobs=-1):
    rows = []
    for name, classifier in build_models(jobs).items():
        prepare = yes_no_features() if name == "Naive Bayes" else scaled_features()
        predicted = make_pipeline(prepare, classifier).fit(x_train, y_train).predict(x_test)
        rows.append({
            "algorithm": name,
            "accuracy": accuracy_score(y_test, predicted),
            "cancellations caught": recall_score(y_test, predicted),
            "cancellation precision": precision_score(y_test, predicted),
        })
        print(f"Finished {name}", flush=True)
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/Hotel Reservations.csv")
    p.add_argument("--train-size", type=int, default=25000)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args()

    split = split_bookings(*load_bookings(args.data), args.train_size)
    print(f"Training on {len(split[0])} bookings, testing on {len(split[1])}")
    print(compare(*split, jobs=args.jobs).to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
