"""Select probability calibration on development data and evaluate the frozen model."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from compare_baseline import load_labeled_split
from train_baseline import ROOT, TARGET


def predict_positive(model, predictors, frame):
    positive_index = model.classes_.tolist().index(1)
    return model.predict_proba(frame[predictors])[:, positive_index].astype("float64")


def log_odds(scores):
    epsilon = np.finfo("float64").eps
    clipped = np.clip(scores, epsilon, 1 - epsilon)
    return (np.log(clipped) - np.log1p(-clipped)).reshape(-1, 1)


def fit_calibrator(method, scores, target):
    if method == "platt":
        return LogisticRegression(C=1e6, max_iter=1000).fit(log_odds(scores), target)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(scores, target)
    return None


def calibrated_scores(method, calibrator, scores):
    if method == "platt":
        return calibrator.predict_proba(log_odds(scores))[:, 1]
    if method == "isotonic":
        return calibrator.predict(scores)
    return scores


def summarize(target, scores):
    rankable = target.nunique() == 2
    return {
        "trials": len(target),
        "positive_trials": int(target.sum()),
        "positive_rate": target.mean(),
        "mean_predicted_probability": float(np.mean(scores)),
        "roc_auc": roc_auc_score(target, scores) if rankable else float("nan"),
        "average_precision": average_precision_score(target, scores) if rankable else float("nan"),
        "brier_score": brier_score_loss(target, scores, pos_label=1),
    }


def calibrate(args):
    if args.frozen.exists():
        raise SystemExit(f"Frozen model already exists at {args.frozen}")
    model = joblib.load(args.base)
    predictors = model.feature_names_in_.tolist()
    if any(name in {"nct_id", "split"} or name.startswith("label_") for name in predictors):
        raise SystemExit("The model contains IDs, split markers, or labels as predictors")
    development = load_labeled_split(args.features / "val.parquet", predictors, "val")
    fit = development["start_year"].eq(2013)
    compare = development["start_year"].eq(2014)
    if development.loc[fit, TARGET].nunique() != 2 or development.loc[compare, TARGET].nunique() != 2:
        raise SystemExit("The 2013 fit and 2014 comparison each require both classes")
    scores = predict_positive(model, predictors, development)
    rows = []
    for method in ("uncalibrated", "platt", "isotonic"):
        candidate = fit_calibrator(method, scores[fit], development.loc[fit, TARGET])
        probabilities = calibrated_scores(method, candidate, scores[compare])
        rows.append({"method": method, **summarize(development.loc[compare, TARGET], probabilities)})
    selected = min(rows, key=lambda row: row["brier_score"])["method"]
    bundle = {
        "model": model, "predictors": predictors, "method": selected,
        "calibrator": fit_calibrator(selected, scores, development[TARGET]),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "calibration_candidate_fit_year": 2013,
        "calibration_comparison_year": 2014,
        "final_calibration_fit_years": [2013, 2014] if selected != "uncalibrated" else [],
    }
    args.frozen.parent.mkdir(parents=True, exist_ok=True)
    with args.frozen.open("xb") as output:
        joblib.dump(bundle, output)
    metrics = pd.DataFrame(rows)
    metrics.insert(1, "selected", metrics["method"].eq(selected))
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.metrics, index=False)
    print(metrics.to_string(index=False, float_format="{:.6f}".format))
    print(f"Froze {selected} model at {args.frozen}")


def write_curve(predictions, path):
    probabilities = predictions["probability"]
    # Keep tied probabilities in the same bin, even if that yields fewer than ten bins.
    bins = pd.qcut(probabilities, 10, duplicates="drop") if probabilities.nunique() > 1 else 0
    data = predictions.assign(bin=bins).groupby("bin", observed=True).agg(
        trials=(TARGET, "size"),
        mean_predicted_probability=("probability", "mean"),
        observed_positive_rate=(TARGET, "mean"),
    ).reset_index(drop=True)
    data.index += 1
    data.to_csv(path / "calibration_bins.csv", index_label="bin")

    figure = Figure(figsize=(6.7, 6.2), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color="#666666", label="Perfect calibration")
    axis.plot(data["mean_predicted_probability"], data["observed_positive_rate"],
              color="#006C8C", marker="o", linewidth=2, label="Frozen LightGBM")
    axis.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
             xlabel="Mean predicted probability", ylabel="Observed positive rate",
             title="Calibration on held-out trials, 2015–2016")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left", frameon=False)
    figure.savefig(path / "calibration_curve.png", dpi=180)


def evaluate(args):
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Final test results already exist at {args.out}") from None
    bundle = joblib.load(args.frozen)
    predictors = bundle["predictors"]
    test = load_labeled_split(args.features / "test.parquet", predictors, "test")
    phases = pd.read_parquet(args.labels, columns=["nct_id", "phase", "split", TARGET])
    phases = phases.loc[phases["split"].eq("test"), ["nct_id", "phase", TARGET]]
    predictions = test[["nct_id", "start_year", TARGET]].merge(
        phases, on="nct_id", how="left", validate="one_to_one", suffixes=("", "_source"),
    )
    if not predictions[TARGET].eq(predictions.pop(f"{TARGET}_source")).all():
        raise SystemExit("Test targets did not match the label table used to recover trial phase")
    predictions["phase"] = predictions["phase"].fillna("Unknown")
    raw = predict_positive(bundle["model"], predictors, test)
    probabilities = calibrated_scores(bundle["method"], bundle["calibrator"], raw)
    predictions["probability"] = probabilities

    rows = [{"phase": "Overall", **summarize(predictions[TARGET], probabilities)}]
    for phase, group in predictions.groupby("phase", sort=True):
        rows.append({"phase": phase, **summarize(group[TARGET], group["probability"])})
    metrics = pd.DataFrame(rows)
    predictions.to_parquet(args.out / "predictions.parquet", index=False)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    write_curve(predictions, args.out)
    metadata = {
        "test_years": [2015, 2016], "calibration": bundle["method"],
        "frozen_model_sha256": hashlib.sha256(args.frozen.read_bytes()).hexdigest(),
        "base_model_sha256": bundle["base_sha256"],
        "target": TARGET, "positive_label": 1,
        "average_precision": "Non-interpolated sum of precision weighted by increases in recall",
        "calibration_bins": "Up to 10 probability quantile bins with tied scores kept together",
    }
    (args.out / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metrics.to_string(index=False, float_format="{:.6f}".format))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    development = commands.add_parser("calibrate", help="select and freeze calibration using validation data")
    development.add_argument("--base", type=Path, default=ROOT / "models/structured_lightgbm.joblib")
    development.add_argument("--metrics", type=Path, default=ROOT / "reports/calibration_validation.csv")
    development.set_defaults(run=calibrate)
    holdout = commands.add_parser("test", help="evaluate the frozen model on the held-out test split")
    holdout.add_argument("--labels", type=Path, default=ROOT / "data/processed/labels.parquet")
    holdout.add_argument("--out", type=Path, default=ROOT / "reports/final_test")
    holdout.set_defaults(run=evaluate)
    for command in (development, holdout):
        command.add_argument("--features", type=Path, default=ROOT / "features")
        command.add_argument("--frozen", type=Path, default=ROOT / "models/final_structured_lightgbm.joblib")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
