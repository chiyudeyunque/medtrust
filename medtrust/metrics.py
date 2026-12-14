"""Core metric implementations used by MedTrust.

The functions in this module are deliberately dependency-light: NumPy,
scikit-learn and a small amount of SciPy are enough.  Every metric accepts
probabilities for the positive class and returns plain Python floats so that
results can be serialised to JSON without custom encoders.
"""

from __future__ import annotations

import warnings
from typing import Callable, Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

EPS = 1e-6


def _as_arrays(y: Sequence[float], p: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y).astype(int).ravel()
    p_arr = np.asarray(p, dtype=float).ravel()
    if y_arr.size != p_arr.size:
        raise ValueError("y and p must have the same length")
    if y_arr.size == 0:
        raise ValueError("y and p must not be empty")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("p contains NaN or infinite values")
    if np.any((p_arr < 0) | (p_arr > 1)):
        raise ValueError("p must lie in [0, 1]")
    return y_arr, np.clip(p_arr, 0.0, 1.0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def auroc(y: Sequence[float], p: Sequence[float]) -> float:
    """Area under the receiver operating characteristic curve."""
    y_arr, p_arr = _as_arrays(y, p)
    if np.unique(y_arr).size < 2:
        return float("nan")
    return float(roc_auc_score(y_arr, p_arr))


def auprc(y: Sequence[float], p: Sequence[float]) -> float:
    """Area under the precision-recall curve (average precision)."""
    y_arr, p_arr = _as_arrays(y, p)
    if np.unique(y_arr).size < 2:
        return float("nan")
    return float(average_precision_score(y_arr, p_arr))


def brier_score(y: Sequence[float], p: Sequence[float]) -> float:
    """Mean squared error between predicted probability and outcome."""
    y_arr, p_arr = _as_arrays(y, p)
    return float(np.mean((p_arr - y_arr) ** 2))


def brier_skill_score(y: Sequence[float], p: Sequence[float]) -> float:
    """Brier skill relative to the prevalence-only forecast."""
    y_arr, p_arr = _as_arrays(y, p)
    prev = float(np.mean(y_arr))
    denom = prev * (1.0 - prev)
    if denom <= 0:
        return float("nan")
    return float(1.0 - brier_score(y_arr, p_arr) / denom)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return float("nan"), float("nan")
    ph = successes / n
    denom = 1.0 + z * z / n
    centre = (ph + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(ph * (1.0 - ph) / n + z * z / (4.0 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def calibration_bins(
    y: Sequence[float],
    p: Sequence[float],
    bins: int = 10,
    strategy: str = "quantile",
) -> list[dict]:
    """Return per-bin calibration statistics.

    Parameters
    ----------
    strategy:
        ``quantile`` creates equal-frequency bins (recommended for clinical
        data with skewed risk distributions); ``uniform`` creates equal-width
        bins on [0, 1].
    """
    y_arr, p_arr = _as_arrays(y, p)
    if bins < 1:
        raise ValueError("bins must be >= 1")
    if strategy not in {"quantile", "uniform"}:
        raise ValueError("strategy must be 'quantile' or 'uniform'")

    if strategy == "quantile":
        order = np.argsort(p_arr, kind="mergesort")
        splits = np.array_split(order, bins)
    else:
        edges = np.linspace(0.0, 1.0, bins + 1)
        idx = np.searchsorted(edges[1:-1], p_arr, side="right")
        splits = [np.flatnonzero(idx == b) for b in range(bins)]

    rows: list[dict] = []
    for b, ix in enumerate(splits):
        if ix.size == 0:
            continue
        observed = float(np.mean(y_arr[ix]))
        predicted = float(np.mean(p_arr[ix]))
        ci_low, ci_high = wilson_interval(int(np.sum(y_arr[ix])), int(ix.size))
        rows.append(
            {
                "bin": b,
                "n": int(ix.size),
                "mean_predicted": predicted,
                "observed": observed,
                "gap": abs(observed - predicted),
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return rows


def ece_from_bins(rows: Iterable[dict], n: int) -> float:
    rows = list(rows)
    if n <= 0 or not rows:
        return float("nan")
    return float(sum(r["n"] / n * r["gap"] for r in rows))


def expected_calibration_error(
    y: Sequence[float],
    p: Sequence[float],
    bins: int = 10,
    strategy: str = "quantile",
) -> float:
    """Expected calibration error (ECE)."""
    y_arr, _ = _as_arrays(y, p)
    rows = calibration_bins(y_arr, p, bins=bins, strategy=strategy)
    return ece_from_bins(rows, y_arr.size)


def maximum_calibration_error(
    y: Sequence[float],
    p: Sequence[float],
    bins: int = 10,
    strategy: str = "quantile",
) -> float:
    """Maximum calibration error across bins."""
    rows = calibration_bins(y, p, bins=bins, strategy=strategy)
    if not rows:
        return float("nan")
    return float(max(r["gap"] for r in rows))


def calibration_slope_intercept(
    y: Sequence[float], p: Sequence[float]
) -> tuple[float, float]:
    """Fit ``logit(y) = a + b * logit(p)`` and return ``(a, b)``.

    A well-calibrated model has ``a ~= 0`` and ``b ~= 1``.  The fit uses a
    very weak L2 penalty for numerical stability.
    """
    y_arr, p_arr = _as_arrays(y, p)
    if np.unique(y_arr).size < 2:
        return float("nan"), float("nan")
    z = _logit(p_arr)
    if float(np.var(z)) < 1e-12:
        return float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        model.fit(z.reshape(-1, 1), y_arr)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def confusion_at_threshold(
    y: Sequence[float], p: Sequence[float], threshold: float = 0.5
) -> dict:
    y_arr, p_arr = _as_arrays(y, p)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    pred = p_arr >= threshold
    tp = int(np.sum(pred & (y_arr == 1)))
    fp = int(np.sum(pred & (y_arr == 0)))
    tn = int(np.sum(~pred & (y_arr == 0)))
    fn = int(np.sum(~pred & (y_arr == 1)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def threshold_metrics(
    y: Sequence[float], p: Sequence[float], threshold: float = 0.5
) -> dict:
    """Sensitivity, specificity, PPV, NPV, F1 and accuracy at a threshold."""
    cm = confusion_at_threshold(y, p, threshold)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    ppv = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    accuracy = _safe_div(tp + tn, tp + fp + tn + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    return {
        "threshold": float(threshold),
        "sensitivity": {"value": sensitivity},
        "specificity": {"value": specificity},
        "ppv": {"value": ppv},
        "npv": {"value": npv},
        "f1": {"value": f1},
        "accuracy": {"value": accuracy},
        **{f"n_{k}": v for k, v in cm.items()},
    }


def youden_threshold(y: Sequence[float], p: Sequence[float]) -> float:
    """Threshold that maximises Youden's J statistic."""
    y_arr, p_arr = _as_arrays(y, p)
    if np.unique(y_arr).size < 2:
        return float("nan")
    fpr, tpr, thresholds = roc_curve(y_arr, p_arr)
    finite = np.isfinite(thresholds)
    if not np.any(finite):
        return float("nan")
    j = tpr - fpr
    j[~finite] = -np.inf
    return float(thresholds[int(np.argmax(j))])


def threshold_for_sensitivity(
    y: Sequence[float], p: Sequence[float], target: float
) -> float:
    """Lowest threshold that achieves at least ``target`` sensitivity.

    Returns NaN when the target cannot be achieved.
    """
    if not 0.0 < target <= 1.0:
        raise ValueError("target sensitivity must lie in (0, 1]")
    y_arr, p_arr = _as_arrays(y, p)
    if np.unique(y_arr).size < 2:
        return float("nan")
    _, tpr, thresholds = roc_curve(y_arr, p_arr)
    finite = np.isfinite(thresholds) & (tpr >= target)
    if not np.any(finite):
        return float("nan")
    return float(np.max(thresholds[finite]))


def net_benefit(
    y: Sequence[float], p: Sequence[float], threshold: float
) -> float:
    """Net benefit of using the model at a given decision threshold."""
    y_arr, p_arr = _as_arrays(y, p)
    if not 0.0 <= threshold < 1.0:
        raise ValueError("threshold must lie in [0, 1)")
    pred = p_arr >= threshold
    n = y_arr.size
    tp = float(np.sum(pred & (y_arr == 1)))
    fp = float(np.sum(pred & (y_arr == 0)))
    w = threshold / (1.0 - threshold)
    return float(tp / n - fp / n * w)


def decision_curve(
    y: Sequence[float], p: Sequence[float], thresholds: Sequence[float] | None = None
) -> list[dict]:
    """Decision curve analysis for a model, treat-all and treat-none."""
    y_arr, p_arr = _as_arrays(y, p)
    if thresholds is None:
        thresholds = np.arange(0.01, 0.601, 0.01)
    prev = float(np.mean(y_arr))
    rows: list[dict] = []
    for t in thresholds:
        t = float(t)
        if not 0.0 <= t < 1.0:
            continue
        nb_model = net_benefit(y_arr, p_arr, t)
        nb_all = prev - (1.0 - prev) * t / (1.0 - t)
        rows.append(
            {
                "threshold": t,
                "model": nb_model,
                "treat_all": float(nb_all),
                "treat_none": 0.0,
            }
        )
    return rows


def bootstrap_ci(
    y: Sequence[float],
    p: Sequence[float],
    metric: Callable[[Sequence[float], Sequence[float]], float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Stratified percentile bootstrap confidence interval."""
    y_arr, p_arr = _as_arrays(y, p)
    point = float(metric(y_arr, p_arr))
    if n_boot <= 0 or not np.isfinite(point):
        return {"value": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}

    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y_arr == 1)
    neg = np.flatnonzero(y_arr == 0)
    if pos.size < 2 or neg.size < 2:
        return {"value": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}

    values: list[float] = []
    for _ in range(n_boot):
        ix = np.concatenate(
            [
                rng.choice(pos, size=pos.size, replace=True),
                rng.choice(neg, size=neg.size, replace=True),
            ]
        )
        v = float(metric(y_arr[ix], p_arr[ix]))
        if np.isfinite(v):
            values.append(v)
    if len(values) < 10:
        return {"value": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": len(values)}
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": len(values)}


def summary_metrics(
    y: Sequence[float],
    p: Sequence[float],
    threshold: float = 0.5,
    n_boot: int = 0,
    seed: int = 42,
) -> dict:
    """Compute the standard MedTrust metric panel.

    When ``n_boot > 0``, 95% stratified bootstrap intervals are attached to
    AUROC, AUPRC, Brier score and ECE.
    """
    y_arr, p_arr = _as_arrays(y, p)
    prev = float(np.mean(y_arr))
    out: dict = {
        "n": int(y_arr.size),
        "events": int(np.sum(y_arr)),
        "prevalence": prev,
    }

    specs: dict[str, Callable[[Sequence[float], Sequence[float]], float]] = {
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier_score,
        "brier_skill": brier_skill_score,
        "ece": expected_calibration_error,
        "mce": maximum_calibration_error,
    }
    for name, fn in specs.items():
        if n_boot > 0 and name in {"auroc", "auprc", "brier", "ece"}:
            out[name] = bootstrap_ci(y_arr, p_arr, fn, n_boot=n_boot, seed=seed)
        else:
            out[name] = {"value": float(fn(y_arr, p_arr))}

    intercept, slope = calibration_slope_intercept(y_arr, p_arr)
    out["calibration_intercept"] = {"value": intercept}
    out["calibration_slope"] = {"value": slope}
    out.update(threshold_metrics(y_arr, p_arr, threshold))
    return out


def metric_value(entry: dict | float | None) -> float:
    """Small helper for templates: unwrap a metric entry."""
    if entry is None:
        return float("nan")
    if isinstance(entry, dict):
        return float(entry.get("value", float("nan")))
    return float(entry)
