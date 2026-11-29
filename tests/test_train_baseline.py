import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "src" / "train_baseline.py"


@pytest.mark.parametrize("last_split", ["train", "val"])
def test_baseline_fits_only_tabular_training_data(tmp_path, last_split):
    data = pd.DataFrame({
        "nct_id": ["trial1", "trial2", "trial3", "trial4"],
        "split": ["train", "train", "train", last_split],
        "label_broad": [0, 0, 1, 1],
        "label_future": [0, 0, 1, 1],
        "start_year": [2005, 2006, 2007, 2008],
        "n_arms": [1, 2, 3, 4],
        "phase=PHASE2": [0, 0, 1, 1],
        "n_secondary_outcomes__missing": [0, 0, 1, 1],
        "lead_sponsor=Example": [0, 1, 0, 1],
        "text_brief_summary=result": [0.0, 0.0, 0.5, 0.7],
    })
    train_path = tmp_path / "train.parquet"
    model_path = tmp_path / "model.joblib"
    data.to_parquet(train_path, index=False)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--train", str(train_path), "--out", str(model_path)],
        capture_output=True,
        text=True,
    )
    if last_split == "val":
        assert "training split" in result.stderr
        assert result.returncode != 0
        assert not model_path.exists()
        return

    assert result.returncode == 0, result.stderr
    model = joblib.load(model_path)
    assert set(model.feature_names_in_) == {"start_year", "n_arms", "phase=PHASE2"}
    scaler = model.named_steps["preprocess"].named_transformers_["numeric"]
    assert dict(zip(scaler.feature_names_in_, scaler.mean_)) == {
        "start_year": 2006.5,
        "n_arms": 2.5,
    }
    scores = model.predict_proba(data[list(model.feature_names_in_)])[:, 1]
    assert scores[0] < scores[-1]
