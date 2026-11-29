"""Train and compare the planned model families on the temporal validation split."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from compare_baseline import load_labeled_split
from train_baseline import ROOT, TARGET


def validation_metrics(model, predictors, validation):
    positive_index = model.classes_.tolist().index(1)
    scores = model.predict_proba(validation[predictors])[:, positive_index].astype("float64")
    return {
        "roc_auc": roc_auc_score(validation[TARGET], scores),
        "average_precision": average_precision_score(validation[TARGET], scores),
        "brier_score": brier_score_loss(validation[TARGET], scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "features")
    parser.add_argument("--baseline", type=Path, default=ROOT / "models/tabular_baseline.joblib")
    parser.add_argument("--out-models", type=Path, default=ROOT / "models")
    parser.add_argument("--out-metrics", type=Path, default=ROOT / "reports/model_family_validation.csv")
    args = parser.parse_args()

    baseline = joblib.load(args.baseline)
    tabular = baseline.feature_names_in_.tolist()
    if any(name in {"nct_id", "split"} or name.startswith("label_") for name in tabular):
        parser.error("the baseline contains IDs, split markers, or labels as predictors")
    train_path = args.features / "train.parquet"
    text = [
        name for name in pq.ParquetFile(train_path).schema_arrow.names
        if name.startswith("text_eligibility_criteria=")
    ]
    if not text or set(text).intersection(tabular):
        parser.error("the comparison needs eligibility TF-IDF features outside the tabular baseline")
    combined = tabular + text

    train = load_labeled_split(train_path, combined, "train")
    validation = load_labeled_split(args.features / "val.parquet", combined, "val")
    if train["nct_id"].isin(validation["nct_id"]).any():
        parser.error("training and validation contain overlapping trial IDs")
    target = train[TARGET].astype(int)

    tree_settings = {
        "n_estimators": 300, "learning_rate": 0.05, "min_child_samples": 50,
        "reg_lambda": 1.0, "random_state": 42, "n_jobs": 4, "verbosity": -1,
        "deterministic": True, "force_col_wise": True,
    }
    tree_grid = [{**tree_settings, "num_leaves": leaves} for leaves in (7, 15, 31)]
    experiments = (
        ("majority_class", [], DummyClassifier, [{"strategy": "prior"}]),
        ("structured_lightgbm", tabular, LGBMClassifier, tree_grid),
        ("eligibility_logistic", text, LogisticRegression,
         [{"C": c, "max_iter": 1000} for c in (0.1, 1.0, 10.0)]),
        ("combined_lightgbm", combined, LGBMClassifier, tree_grid),
    )
    rows = [{
        "model": "tabular_baseline", "predictors": len(tabular), "selected": True,
        "parameters": json.dumps(baseline["classifier"].get_params(), sort_keys=True),
        **validation_metrics(baseline, tabular, validation),
    }]
    args.out_models.mkdir(parents=True, exist_ok=True)
    for name, predictors, estimator, grid in experiments:
        print(f"Fitting {name} ({len(grid)} settings)", flush=True)
        candidates = []
        training_features = train[predictors]
        for parameters in grid:
            model = estimator(**parameters).fit(training_features, target)
            row = {
                "model": name, "predictors": len(predictors), "selected": False,
                "parameters": json.dumps(parameters, sort_keys=True),
                **validation_metrics(model, predictors, validation),
            }
            rows.append(row)
            candidates.append((row, model))
        best, fitted = max(candidates, key=lambda candidate: (
            candidate[0]["average_precision"], candidate[0]["roc_auc"],
        ))
        best["selected"] = True
        joblib.dump(fitted, args.out_models / f"{name}.joblib")

    metrics = pd.DataFrame(rows)
    metrics.insert(1, "validation_trials", len(validation))
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out_metrics, index=False)
    summary = metrics.loc[metrics["selected"]].drop(columns=["selected", "parameters"])
    print(summary.to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
