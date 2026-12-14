import json
from pathlib import Path

import numpy as np
import pandas as pd

from medtrust.cli import main
from medtrust.pipeline import run_audit


def _make_data(path: Path, n: int = 240) -> None:
    rng = np.random.default_rng(5)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    cat = rng.integers(0, 2, n)
    sex = rng.integers(0, 2, n)
    age = rng.integers(30, 85, n)
    logit = -0.4 + 1.2 * x1 - 0.8 * x2 + 0.5 * cat + 0.03 * (age - 60)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "cat": cat,
            "sex": sex,
            "age": age,
            "outcome": y,
        }
    )
    frame.to_csv(path, index=False)


def _config(data_path: Path, out_dir: Path) -> dict:
    return {
        "data": {
            "path": str(data_path),
            "target": "outcome",
            "features": ["x1", "x2", "x3", "cat", "sex", "age"],
            "numeric": ["x1", "x2", "x3", "age"],
            "categorical": ["cat", "sex"],
            "sensitive": ["sex", "age_group"],
            "derive": {
                "age_group": {
                    "from": "age",
                    "bins": [0, 60, 120],
                    "labels": ["<60", ">=60"],
                    "right": False,
                }
            },
            "exclude": ["time"],
            "notes": "synthetic smoke-test data",
        },
        "model": {"name": "logistic_regression", "params": {}},
        "evaluation": {
            "n_splits": 3,
            "calibration_fraction": 0.2,
            "threshold": 0.5,
            "bootstrap": 50,
            "min_group_size": 20,
            "min_events": 5,
            "importance_repeats": 2,
        },
        "stress": {"missing": [0.1], "gaussian": [0.1]},
        "report": {"title": "Test audit", "output_dir": str(out_dir)},
        "seed": 7,
    }


def test_run_audit_writes_outputs(tmp_path):
    data_path = tmp_path / "data.csv"
    _make_data(data_path)
    out_dir = tmp_path / "report"
    results = run_audit(_config(data_path, out_dir), output_dir=out_dir, write_report=True, verbose=False)

    assert results["overall"]["calibrated"]["auroc"]["value"] > 0.5
    assert len(results["predictions"]["calibrated"]) == 240
    assert len(results["stress"]) == 2
    assert len(results["subgroups"]["rows"]) >= 4
    assert "sex" in results["groups"]
    assert (out_dir / "report.html").exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "figures" / "calibration.png").exists()
    report_html = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "决策阈值探索器" in report_html
    assert "report-data" in report_html

    payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert payload["tool"]["name"] == "MedTrust"
    assert "trustcard" in payload
    assert "recommendations" in payload


def test_cli_version(capsys):
    assert main(["version"]) == 0
    assert "MedTrust" in capsys.readouterr().out
