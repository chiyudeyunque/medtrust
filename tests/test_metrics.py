import numpy as np
import pytest

from medtrust.metrics import (
    auroc,
    brier_score,
    calibration_slope_intercept,
    decision_curve,
    ece_from_bins,
    expected_calibration_error,
    net_benefit,
    summary_metrics,
    threshold_for_sensitivity,
    youden_threshold,
)


def test_perfect_discrimination_and_brier():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.02, 0.05, 0.10, 0.90, 0.95, 0.98]
    assert auroc(y, p) == pytest.approx(1.0)
    assert brier_score(y, p) < 0.01


def test_inverse_discrimination():
    y = [0, 0, 1, 1]
    p = [0.9, 0.8, 0.2, 0.1]
    assert auroc(y, p) == pytest.approx(0.0)


def test_ece_known_value():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    assert expected_calibration_error(y, p, bins=2, strategy="quantile") == pytest.approx(0.15)
    rows = [
        {"n": 2, "gap": 0.15},
        {"n": 2, "gap": 0.15},
    ]
    assert ece_from_bins(rows, 4) == pytest.approx(0.15)


def test_bootstrap_interval_contains_point():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, 300), 0.01, 0.99)
    result = summary_metrics(y, p, n_boot=200, seed=7)["auroc"]
    assert result["ci_low"] <= result["value"] <= result["ci_high"]
    assert result["n_boot"] > 0


def test_net_benefit_and_decision_curve():
    y = [1, 1, 0, 0]
    p = [0.9, 0.8, 0.2, 0.1]
    assert net_benefit(y, p, 0.5) == pytest.approx(0.5)
    curve = decision_curve(y, p, thresholds=[0.2, 0.5])
    assert len(curve) == 2
    assert curve[1]["treat_none"] == 0.0


def test_threshold_helpers():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.05, 0.10, 0.20, 0.80, 0.90, 0.95]
    t = threshold_for_sensitivity(y, p, 0.95)
    assert 0.0 <= t <= 1.0
    j = youden_threshold(y, p)
    assert 0.0 <= j <= 1.0


def test_calibration_slope_on_well_calibrated_data():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1, 4000)
    p_true = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p_true)
    intercept, slope = calibration_slope_intercept(y, p_true)
    assert abs(intercept) < 0.15
    assert abs(slope - 1.0) < 0.15
