"""Interactive, self-contained HTML report generation."""

from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

TRANSPARENT_GIF = (
    "data:image/gif;base64,"
    "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="
)


def _clean(value):
    """Convert numpy objects and non-finite floats to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _data_uri(path: Path | None) -> str:
    if not path or not Path(path).exists():
        return TRANSPARENT_GIF
    payload = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _attribute_labels() -> dict[str, str]:
    return {
        "sex": "性别",
        "gender": "性别",
        "age_group": "年龄组",
        "race": "种族",
        "ethnicity": "族裔",
        "insurance": "保险",
        "site": "中心",
        "hospital": "医院",
    }


def render_report(results: dict, fig_paths: Mapping[str, Path] | None = None) -> str:
    template_path = Path(__file__).parent / "templates" / "report.html"
    template = template_path.read_text(encoding="utf-8")
    fig_paths = fig_paths or {}

    config = results.get("config", {})
    data_cfg = config.get("data", {})
    data = results.get("data", {})
    model = results.get("model", {})
    evaluation = config.get("evaluation", {})
    data_path = Path(str(data_cfg.get("path", ""))).name

    title = config.get("report", {}).get("title") or "MedTrust 临床可信度档案"
    subtitle = config.get("report", {}).get("subtitle") or (
        f"{model.get('display_name', 'Model')} · {data.get('target', 'outcome')} · "
        f"n={data.get('n', '—')} · events={data.get('events', '—')}"
    )
    meta_line = (
        f"{model.get('display_name', 'Model')} · {data_path} · "
        f"n={data.get('n', '—')} · events={data.get('events', '—')} · "
        f"generated {results.get('generated_at', '—')}"
    )

    figures = {
        "dca": _data_uri(fig_paths.get("dca")),
        "robustness": _data_uri(fig_paths.get("robustness")),
        "importance": _data_uri(fig_paths.get("importance")),
    }

    payload = {
        "meta": {
            "title": title,
            "subtitle": subtitle,
            "meta_line": meta_line,
            "model": model.get("display_name", "Model"),
            "model_name": model.get("name", ""),
            "dataset": data_path or "dataset",
            "target": data.get("target", "outcome"),
            "n": data.get("n"),
            "events": data.get("events"),
            "prevalence": data.get("prevalence"),
            "generated_at": results.get("generated_at"),
            "version": results.get("tool", {}).get("version", "0.1.0"),
            "threshold": evaluation.get("threshold", 0.5),
            "n_splits": evaluation.get("n_splits"),
            "calibration_fraction": evaluation.get("calibration_fraction"),
            "bootstrap": evaluation.get("bootstrap"),
            "seed": config.get("seed"),
            "notes": data.get("notes", ""),
            "excluded": data.get("excluded", []),
            "features": data.get("features", []),
            "sensitive": data.get("sensitive", []),
            "groups": data.get("groups", {}),
        },
        "model": model,
        "overall": results.get("overall", {}),
        "subgroups": results.get("subgroups", {}),
        "stress": results.get("stress", []),
        "importance": results.get("importance", []),
        "decision_curve": results.get("decision_curve", []),
        "trustcard": results.get("trustcard", {}),
        "recommendations": results.get("recommendations", []),
        "fold_info": results.get("fold_info", []),
        "group_labels": data_cfg.get("group_labels", {}),
        "attribute_labels": _attribute_labels(),
        "samples": {
            "y": results.get("target", []),
            "raw": results.get("predictions", {}).get("raw", []),
            "calibrated": results.get("predictions", {}).get("calibrated", []),
            "groups": results.get("groups", {}),
        },
        "figures": figures,
        "repo_url": "https://github.com/chiyudeyunque/medtrust",
    }

    data_json = json.dumps(
        _clean(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("</", "<\\/")

    replacements = {
        "TITLE": html.escape(title),
        "SUBTITLE": html.escape(subtitle),
        "META": html.escape(meta_line),
        "DATA_JSON": data_json,
        "FIG_DCA": figures["dca"],
        "FIG_ROBUSTNESS": figures["robustness"],
        "FIG_IMPORTANCE": figures["importance"],
        "VERSION": html.escape(str(results.get("tool", {}).get("version", "0.1.0"))),
    }
    for key, value in replacements.items():
        template = template.replace("{{" + key + "}}", value)
    return template
