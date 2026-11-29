"""Fit and save the tabular logistic regression baseline for label_broad."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from split import SPLITS


ROOT = Path(__file__).resolve().parents[1]
TARGET = "label_broad"
NUMERIC = {
    "start_year", "min_age_years", "max_age_years", "age_range_years",
    "n_arms", "n_interventions", "n_primary_outcomes", "eligibility_word_count",
}
BINARY = {"adult_only", "pediatric_only"}
CATEGORICAL = {
    "phase", "allocation", "intervention_model", "primary_purpose", "masking",
    "lead_sponsor_class", "org_class", "responsible_party_type", "has_dmc",
    "healthy_volunteers", "sex", "arm_types", "who_masked", "std_ages",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "features/train.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "models/tabular_baseline.joblib")
    args = parser.parse_args()

    columns = pq.ParquetFile(args.train).schema_arrow.names
    numeric = [column for column in columns if column in NUMERIC]
    indicators = []
    for column in columns:
        source, separator, _ = column.partition("=")
        if column in BINARY:
            indicators.append(column)
        elif separator and source in CATEGORICAL:
            indicators.append(column)
        elif column.endswith("__missing") and column.removesuffix("__missing") in NUMERIC | CATEGORICAL:
            indicators.append(column)

    predictors = numeric + indicators
    train = pd.read_parquet(args.train, columns=["split", TARGET, *predictors])
    first_year, last_year = SPLITS["train"]
    if train.empty or not train["split"].isin(["train"]).all():
        parser.error("the input must contain only rows from the training split")
    if not train["start_year"].between(first_year, last_year).all():
        parser.error(f"training years must be between {first_year} and {last_year}")
    target = train[TARGET]
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        parser.error(f"{TARGET} must contain both classes and only 0 or 1")

    model = Pipeline([
        ("preprocess", ColumnTransformer(
            [("numeric", StandardScaler(), numeric)], remainder="passthrough",
        )),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000)),
    ])
    model.fit(train[predictors], target.astype(int))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / args.out.name
        joblib.dump(model, temporary_path)
        temporary_path.replace(args.out)

    print(f"Trained on {len(train):,} trials with {len(predictors)} predictors.")
    print(f"Saved fitted baseline to {args.out}")


if __name__ == "__main__":
    main()
