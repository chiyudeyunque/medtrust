import numpy as np

from medtrust.calibration import TemperatureScaler
from medtrust.metrics import expected_calibration_error


def test_temperature_scaling_softens_overconfidence():
    rng = np.random.default_rng(11)
    z = rng.normal(0, 1, 3000)
    p_true = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p_true)
    p_over = 1 / (1 + np.exp(-2.0 * z))

    before = expected_calibration_error(y, p_over)
    scaler = TemperatureScaler().fit(y, p_over)
    after = expected_calibration_error(y, scaler.transform(p_over))

    assert scaler.temperature_ > 1.4
    assert after < before
    assert np.all((scaler.transform(p_over) > 0) & (scaler.transform(p_over) < 1))


def test_single_class_returns_identity():
    scaler = TemperatureScaler().fit([0] * 30, np.linspace(0.01, 0.4, 30))
    assert scaler.temperature_ == 1.0
    assert np.allclose(scaler.transform([0.2, 0.8]), [0.2, 0.8])
