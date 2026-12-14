"""Configuration loading for MedTrust."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "data": {
        "positive_label": None,
        "derive": {},
        "exclude": [],
        "notes": "",
        "numeric": None,
        "categorical": None,
        "sensitive": [],
        "group_labels": {},
    },
    "model": {"name": "logistic_regression", "params": {}},
    "evaluation": {
        "n_splits": 5,
        "calibration_fraction": 0.2,
        "threshold": 0.5,
        "bootstrap": 1000,
        "min_group_size": 20,
        "min_events": 5,
        "importance_repeats": 10,
    },
    "stress": {"missing": [0.1, 0.2, 0.3], "gaussian": [0.1, 0.2], "uniform": [], "scale": []},
    "report": {
        "title": "MedTrust 临床可信度档案",
        "subtitle": "",
        "output_dir": "reports/audit",
        "include_plots": True,
    },
    "seed": 42,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


@dataclass
class AuditConfig:
    data: dict
    model: dict
    evaluation: dict
    stress: dict
    report: dict
    seed: int = 42
    base_dir: Path = field(default_factory=lambda: Path.cwd(), repr=False, compare=False)

    @classmethod
    def from_dict(cls, raw: dict) -> "AuditConfig":
        merged = _deep_merge(DEFAULTS, raw or {})
        return cls(
            data=merged["data"],
            model=merged["model"],
            evaluation=merged["evaluation"],
            stress=merged["stress"],
            report=merged["report"],
            seed=int(merged.get("seed", 42)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AuditConfig":
        path = Path(path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        cfg = cls.from_dict(raw)
        cfg.base_dir = path.parent
        data_path = Path(str(cfg.data.get("path", ""))).expanduser()
        if not data_path.is_absolute():
            cfg.data["path"] = str((path.parent / data_path).resolve())
        return cfg

    def to_dict(self) -> dict:
        return {
            "data": deepcopy(self.data),
            "model": deepcopy(self.model),
            "evaluation": deepcopy(self.evaluation),
            "stress": deepcopy(self.stress),
            "report": deepcopy(self.report),
            "seed": self.seed,
        }

    def validate(self) -> None:
        if not self.data.get("path"):
            raise ValueError("data.path is required")
        if not self.data.get("target"):
            raise ValueError("data.target is required")
        if not self.data.get("features"):
            raise ValueError("data.features must be a non-empty list")
        if self.model.get("name") not in {
            "logistic_regression",
            "logistic",
            "random_forest",
            "gradient_boosting",
            "hist_gradient_boosting",
        }:
            raise ValueError(
                "model.name must be one of logistic_regression, random_forest, "
                "gradient_boosting, hist_gradient_boosting"
            )
        if int(self.evaluation.get("n_splits", 5)) < 2:
            raise ValueError("evaluation.n_splits must be >= 2")
        frac = float(self.evaluation.get("calibration_fraction", 0.2))
        if not 0.0 < frac < 0.5:
            raise ValueError("evaluation.calibration_fraction must lie in (0, 0.5)")
