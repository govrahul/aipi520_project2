"""Compare the saved tabular baseline with an expanded model on validation data."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from split import SPLITS
from train_baseline import ROOT, TARGET


EXPERIMENT_SOURCES = {
    "disease_intervention": {
        "conditions", "keywords", "intervention_types", "intervention_names",
        "condition_mesh_terms", "condition_mesh_ancestors",
        "intervention_mesh_terms", "intervention_mesh_ancestors",
    },
    # Sponsor class is already part of the tabular baseline.
    "sponsor": {"lead_sponsor", "collaborator_classes"},
}


def load_labeled_split(path: Path, predictors: list[str], split: str) -> pd.DataFrame:
    columns = list(dict.fromkeys(["nct_id", "split", "start_year", TARGET, *predictors]))
    frame = pd.read_parquet(path, columns=columns)
    first_year, last_year = SPLITS[split]
    if frame.empty or not frame["split"].isin([split]).all():
        raise ValueError(f"{path} must contain only rows from the {split} split")
    if not frame["start_year"].between(first_year, last_year).all():
        raise ValueError(f"{path} must have start years between {first_year} and {last_year}")
    if not frame[TARGET].isin([0, 1]).all() or frame[TARGET].nunique() != 2:
        raise ValueError(f"{path} must contain both classes and only 0 or 1 in {TARGET}")
    if frame["nct_id"].isna().any() or frame["nct_id"].duplicated().any():
        raise ValueError(f"{path} must contain a unique ID for each trial")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENT_SOURCES, default="disease_intervention")
    parser.add_argument("--features", type=Path, default=ROOT / "features")
    parser.add_argument("--baseline", type=Path, default=ROOT / "models/tabular_baseline.joblib")
    parser.add_argument("--out-model", type=Path)
    parser.add_argument("--out-metrics", type=Path)
    args = parser.parse_args()
    experiment = args.experiment
    out_model = args.out_model or ROOT / "models" / f"{experiment}.joblib"
    report_name = "model_validation.csv" if experiment == "disease_intervention" else "sponsor_validation.csv"
    out_metrics = args.out_metrics or ROOT / "reports" / report_name

    baseline = joblib.load(args.baseline)
    baseline_predictors = baseline.feature_names_in_.tolist()
    if any(name in {"nct_id", "split"} or name.startswith("label_") for name in baseline_predictors):
        parser.error("the baseline contains trial IDs, split markers, or labels as predictors")

    train_path = args.features / "train.parquet"
    sources = EXPERIMENT_SOURCES[experiment]
    added_predictors = [
        name for name in pq.ParquetFile(train_path).schema_arrow.names
        if ("=" in name and name.partition("=")[0] in sources)
        or (name.endswith("__missing") and name.removesuffix("__missing") in sources)
    ]
    if not added_predictors or set(baseline_predictors).intersection(added_predictors):
        parser.error(f"the {experiment} comparison needs predictors outside the baseline")
    expanded_predictors = baseline_predictors + added_predictors

    train = load_labeled_split(train_path, expanded_predictors, "train")
    val = load_labeled_split(args.features / "val.parquet", expanded_predictors, "val")
    if train["nct_id"].isin(val["nct_id"]).any():
        parser.error("training and validation contain overlapping trial IDs")

    expanded = clone(baseline).fit(train[expanded_predictors], train[TARGET].astype(int))
    results = []
    for name, model, predictors in (
        ("tabular_baseline", baseline, baseline_predictors),
        (experiment, expanded, expanded_predictors),
    ):
        probabilities = model.predict_proba(val[predictors])[:, model.classes_.tolist().index(1)]
        results.append({
            "model": name,
            "validation_trials": len(val),
            "predictors": len(predictors),
            "roc_auc": roc_auc_score(val[TARGET], probabilities),
            "average_precision": average_precision_score(val[TARGET], probabilities),
        })

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(expanded, out_model)
    metrics = pd.DataFrame(results)
    metrics.to_csv(out_metrics, index=False)
    print(metrics.to_string(index=False, float_format="{:.5f}".format))
    print(f"Validation positive rate: {val[TARGET].mean():.5f}")


if __name__ == "__main__":
    main()
