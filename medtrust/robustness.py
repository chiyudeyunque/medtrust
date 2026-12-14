"""Stress tests for tabular clinical prediction models."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def perturb_dataframe(
    X: pd.DataFrame,
    numeric_cols: Sequence[str],
    kind: str,
    severity: float,
    rng: np.random.Generator,
    reference_std: pd.Series | None = None,
) -> pd.DataFrame:
    """Return a perturbed copy of ``X``.

    Supported perturbations
    -----------------------
    missing
        Randomly blank cells (MCAR).  Applied to every model feature so that
        the imputation pipeline is exercised end to end.
    gaussian
        Add zero-mean Gaussian noise to continuous features.  The standard
        deviation is ``severity`` times the training-set standard deviation.
    uniform
        Add uniform noise on ``[-severity, +severity]`` times the training
        standard deviation.
    scale
        Multiply continuous features by ``1 + severity`` (a simple
        measurement-shift scenario).
    """
    if severity < 0:
        raise ValueError("severity must be non-negative")
    if kind not in {"missing", "gaussian", "uniform", "scale"}:
        raise ValueError(f"Unknown perturbation kind: {kind}")

    out = X.copy()
    numeric = [c for c in numeric_cols if c in out.columns]

    if kind == "missing":
        for col in out.columns:
            mask = rng.random(len(out)) < severity
            out.loc[mask, col] = np.nan
        return out

    if reference_std is None:
        std = out[numeric].std(ddof=0).replace(0, 1.0)
    else:
        std = reference_std.reindex(numeric).fillna(0.0)
        std = std.replace(0, 1.0)

    if kind == "gaussian":
        for col in numeric:
            out[col] = out[col].astype(float) + rng.normal(
                0.0, severity * float(std[col]), size=len(out)
            )
    elif kind == "uniform":
        for col in numeric:
            out[col] = out[col].astype(float) + rng.uniform(
                -severity * float(std[col]), severity * float(std[col]), size=len(out)
            )
    elif kind == "scale":
        for col in numeric:
            out[col] = out[col].astype(float) * (1.0 + severity)
    return out
