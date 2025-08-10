"""Train the cancellation model and evaluate it on unseen bookings."""
import argparse
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from dataset import load_bookings
from model import build_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/Hotel Reservations.csv")
    p.add_argument("--train-size", type=int, default=25000)
    p.add_argument("--output", default="artifacts/model.joblib")
    args = p.parse_args()

    features, labels = load_bookings(args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, train_size=args.train_size, stratify=labels, random_state=42)
    print(f"Training on {len(x_train)} bookings, testing on {len(x_test)}")
    model = build_model().fit(x_train, y_train)

    predicted = model.predict(x_test)
    baseline = max(y_test.mean(), 1 - y_test.mean())
    print(f"Test accuracy: {accuracy_score(y_test, predicted):.3f} (majority class: {baseline:.3f})")
    print(classification_report(y_test, predicted, target_names=["Kept", "Canceled"]))
    print(confusion_matrix(y_test, predicted))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    print("Saved", output)


if __name__ == "__main__":
    main()
