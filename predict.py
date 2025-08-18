"""Add cancellation probabilities to a CSV of bookings."""
import argparse

import joblib
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", default="artifacts/model.joblib")
    args = p.parse_args()

    bookings = pd.read_csv(args.input)
    model = joblib.load(args.model)
    chance = model.predict_proba(bookings[list(model.feature_names_in_)])[:, 1]
    bookings["cancellation_probability"] = chance.round(3)
    bookings.to_csv(args.output, index=False)
    print(f"Scored {len(bookings)} bookings to {args.output}")


if __name__ == "__main__":
    main()
