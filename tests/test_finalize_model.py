import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "src" / "finalize_model.py"


def test_test_evaluation_refuses_to_overwrite_existing_results(tmp_path):
    output = tmp_path / "final_test"
    output.mkdir()
    scores = output / "metrics.csv"
    scores.write_text("original results\n")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "test", "--out", str(output),
         "--features", str(tmp_path / "missing_features")],
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert "test results already exist" in result.stderr
    assert scores.read_text() == "original results\n"
