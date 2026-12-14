"""Subgroup performance auditing.

The module reports *performance* gaps (AUROC, sensitivity, ECE) rather than
statistical parity.  In a clinical setting, a model that is equally accurate
and equally calibrated across groups is usually more defensible than one that
merely reproduces the same positive rate.  The choice is documented in the
paper and in ``docs/metrics.md``.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .metrics import (
    auprc,
    auroc,
    bootstrap_ci,
    brier_score,
    expected_calibration_error,
    summary_metrics,
)


def _display_value(value, labels: Mapping[str, str] | None) -> str:
    if pd.isna(value):
        return "缺失"
    raw = str(value)
    if labels:
        return str(labels.get(raw, raw))
    return raw


def subgroup_table(
    y: Sequence[float],
    p: Sequence[float],
    groups: pd.DataFrame,
    threshold: float = 0.5,
    labels: Mapping[str, Mapping[str, str]] | None = None,
    min_group_size: int = 20,
    min_events: int = 5,
    n_boot: int = 0,
    seed: int = 42,
    p_calibration: Sequence[float] | None = None,
) -> dict:
    """Compute per-group metrics and gaps for every sensitive attribute.

    Parameters
    ----------
    groups:
        DataFrame whose columns are sensitive attributes.  Its index must
        align with ``y`` and ``p``.
    labels:
        Optional mapping ``{attribute: {raw_value: display_label}}``.
    min_group_size, min_events:
        Groups below either threshold are flagged ``reliable=False`` and are
        excluded from gap calculations.  They are still shown in the report so
        that missing evidence is visible rather than silently dropped.
    """
    y_arr = np.asarray(y).astype(int).ravel()
    p_arr = np.asarray(p, dtype=float).ravel()
    p_cal = p_arr if p_calibration is None else np.asarray(p_calibration, dtype=float).ravel()
    if len(y_arr) != len(p_arr) or len(y_arr) != len(p_cal):
        raise ValueError("y, p and p_calibration must have the same length")
    if not isinstance(groups, pd.DataFrame):
        raise TypeError("groups must be a pandas DataFrame")
    if len(groups) != len(y_arr):
        raise ValueError("groups must have the same number of rows as y")

    rows: list[dict] = []
    gap_rows: list[dict] = []

    for attribute in groups.columns:
        series = groups[attribute]
        levels = list(pd.unique(series))
        attr_rows: list[dict] = []
        for level in levels:
            if pd.isna(level):
                mask = series.isna().to_numpy()
            else:
                mask = (series == level).to_numpy()
            n = int(np.sum(mask))
            if n == 0:
                continue
            events = int(np.sum(y_arr[mask]))
            reliable = bool(n >= min_group_size and events >= min_events)

            base = summary_metrics(
                y_arr[mask], p_cal[mask], threshold=threshold, n_boot=0, seed=seed
            )
            auroc_ci = {"ci_low": float("nan"), "ci_high": float("nan")}
            if reliable and n_boot > 0:
                auroc_ci = bootstrap_ci(
                    y_arr[mask],
                    p_arr[mask],
                    auroc,
                    n_boot=n_boot,
                    seed=seed,
                )
            row = {
                "attribute": str(attribute),
                "group": _display_value(level, (labels or {}).get(attribute)),
                "raw_group": "缺失" if pd.isna(level) else str(level),
                "n": n,
                "events": events,
                "prevalence": float(np.mean(y_arr[mask])),
                "auroc": float(auroc(y_arr[mask], p_arr[mask])),
                "auroc_low": float(auroc_ci["ci_low"]),
                "auroc_high": float(auroc_ci["ci_high"]),
                "auprc": float(auprc(y_arr[mask], p_arr[mask])),
                "brier": float(brier_score(y_arr[mask], p_cal[mask])),
                "ece": float(expected_calibration_error(y_arr[mask], p_cal[mask])),
                "sensitivity": float(base["sensitivity"]["value"]),
                "specificity": float(base["specificity"]["value"]),
                "ppv": float(base["ppv"]["value"]),
                "reliable": reliable,
            }
            attr_rows.append(row)
            rows.append(row)

        reliable_rows = [r for r in attr_rows if r["reliable"]]
        if len(reliable_rows) >= 2:
            for metric in ("auroc", "sensitivity", "ece", "brier"):
                vals = [r[metric] for r in reliable_rows if np.isfinite(r[metric])]
                if len(vals) < 2:
                    continue
                gap = float(max(vals) - min(vals))
                if metric in {"ece", "brier"}:
                    worst = max(reliable_rows, key=lambda r: r[metric])
                    best = min(reliable_rows, key=lambda r: r[metric])
                else:
                    worst = min(reliable_rows, key=lambda r: r[metric])
                    best = max(reliable_rows, key=lambda r: r[metric])
                gap_rows.append(
                    {
                        "attribute": str(attribute),
                        "metric": metric,
                        "gap": gap,
                        "worst_group": worst["group"],
                        "best_group": best["group"],
                        "worst_value": float(worst[metric]),
                        "best_value": float(best[metric]),
                        "n_reliable_groups": len(reliable_rows),
                    }
                )

    def _max_gap(metric: str) -> float:
        vals = [g["gap"] for g in gap_rows if g["metric"] == metric]
        return float(max(vals)) if vals else float("nan")

    return {
        "rows": rows,
        "gaps": gap_rows,
        "max_auroc_gap": _max_gap("auroc"),
        "max_sensitivity_gap": _max_gap("sensitivity"),
        "max_ece_gap": _max_gap("ece"),
        "max_brier_gap": _max_gap("brier"),
        "min_group_size": int(min_group_size),
        "min_events": int(min_events),
    }


def group_counts(groups: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Counts used in the data card."""
    out: dict[str, dict[str, int]] = {}
    for col in groups.columns:
        counts = groups[col].astype("object").where(groups[col].notna(), "缺失").value_counts(dropna=False)
        out[str(col)] = {str(k): int(v) for k, v in counts.items()}
    return out
