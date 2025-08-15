"""Show which booking features the trained forest relies on most."""
import argparse

import joblib
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()

    model = joblib.load(args.model)
    importance = pd.Series(model["forest"].feature_importances_,
                           index=model["encode"].get_feature_names_out())
    print(importance.sort_values(ascending=False).head(args.top).to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
