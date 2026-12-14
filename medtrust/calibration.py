"""Post-hoc probability calibration.

MedTrust currently ships a binary temperature scaler.  It is intentionally
small and model-agnostic: fit it on a held-out calibration set, then transform
the probabilities of a test set.  Fitting the scaler on the same data used for
evaluation would leak information and is therefore not done by the audit
pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class TemperatureScaler:
    """Binary temperature scaling.

    ``p_calibrated = sigmoid(logit(p) / T)``.  ``T > 1`` softens an
    over-confident model; ``T < 1`` sharpens an under-confident one.
    """

    bounds: tuple[float, float] = (0.05, 20.0)
    temperature_: float = 1.0
    n_calibration_: int = 0
    fitted_: bool = False

    def fit(self, y: Sequence[float], p: Sequence[float]) -> "TemperatureScaler":
        y_arr = np.asarray(y).astype(int).ravel()
        p_arr = np.clip(np.asarray(p, dtype=float).ravel(), EPS, 1.0 - EPS)
        if y_arr.size != p_arr.size:
            raise ValueError("y and p must have the same length")
        self.n_calibration_ = int(y_arr.size)
        if y_arr.size < 10 or np.unique(y_arr).size < 2:
            self.temperature_ = 1.0
            self.fitted_ = True
            return self

        z = _logit(p_arr)
        lo, hi = np.log(self.bounds[0]), np.log(self.bounds[1])

        def nll(log_t: float) -> float:
            t = float(np.exp(log_t))
            q = np.clip(_expit(z / t), EPS, 1.0 - EPS)
            return float(-np.mean(y_arr * np.log(q) + (1 - y_arr) * np.log(1 - q)))

        result = minimize_scalar(nll, bounds=(lo, hi), method="bounded")
        if result.success and np.isfinite(result.x):
            self.temperature_ = float(np.exp(result.x))
        else:
            self.temperature_ = 1.0
        self.fitted_ = True
        return self

    def transform(self, p: Sequence[float]) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TemperatureScaler must be fitted before transform()")
        p_arr = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
        return _expit(_logit(p_arr) / self.temperature_)

    def fit_transform(self, y: Sequence[float], p: Sequence[float]) -> np.ndarray:
        return self.fit(y, p).transform(p)


def fit_calibrator(
    y: Sequence[float], p: Sequence[float], method: str = "temperature"
) -> TemperatureScaler:
    """Factory for supported post-hoc calibrators."""
    if method != "temperature":
        raise ValueError("Only method='temperature' is currently supported")
    return TemperatureScaler().fit(y, p)
