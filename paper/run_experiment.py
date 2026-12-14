"""Reproduce the paper's three-model comparison on the UCI heart-failure data.

Run from the repository root:

    python paper/run_experiment.py

The script writes one JSON file per model to ``paper/results``.  It does not
write HTML reports (the CLI demo does that); this keeps the paper experiment
focused and fast.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medtrust.config import AuditConfig  # noqa: E402
from medtrust.metrics import metric_value  # noqa: E402
from medtrust.pipeline import run_audit  # noqa: E402

MODELS = ["logistic_regression", "random_forest", "gradient_boosting"]
OUT = ROOT / "paper" / "results"


def _default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return str(obj)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model in MODELS:
        print(f"\n=== {model} ===", flush=True)
        cfg = AuditConfig.from_yaml(ROOT / "medtrust" / "configs" / "heart_failure.yaml")
        cfg.model["name"] = model
        cfg.model["params"] = {}
        cfg.report["output_dir"] = str(OUT / model)
        results = run_audit(cfg, write_report=False, verbose=True)
        path = OUT / f"{model}.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2, default=_default)
        gap = results["subgroups"]["max_auroc_gap"]
        drops = [
            max(0.0, -float(r["delta_auroc"]))
            for r in results["stress"]
            if np.isfinite(r.get("delta_auroc", float("nan")))
        ]
        summary[model] = {
            "auroc_raw": metric_value(results["overall"]["raw"]["auroc"]),
            "auroc_cal": metric_value(results["overall"]["calibrated"]["auroc"]),
            "ece_raw": metric_value(results["overall"]["raw"]["ece"]),
            "ece_cal": metric_value(results["overall"]["calibrated"]["ece"]),
            "slope": metric_value(results["overall"]["calibrated"]["calibration_slope"]),
            "max_auroc_gap": gap,
            "max_auroc_drop": max(drops) if drops else float("nan"),
        }
        print(f"saved {path}", flush=True)
    with (OUT / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
