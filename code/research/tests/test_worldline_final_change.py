"""Causal constructed observations, fully warmed profiles and separate channels."""

import numpy as np

from worldline_final.change import (
    inputs,
    simulate,
    neural_profiles,
    statistical_profiles,
    statistics,
    alerts,
)
from worldline_final.common import setup
from worldline_final.training import make_model, model_spec


def test_synthetic_neural_profile_has_exact_teacher_free_causal_prefix():
    setup(161160)
    simulation = simulate(161160, "issuer_slope", days=650, names=4)
    altered = {
        key: value.copy() if isinstance(value, np.ndarray) else value
        for key, value in simulation.items()
    }
    altered["returns"][594:] *= 2
    original, changed = inputs(simulation), inputs(altered)
    model = make_model(model_spec(), "cpu").eval()
    before = neural_profiles(model, original, "R", "cpu", times=[503, 593])
    after = neural_profiles(model, changed, "R", "cpu", times=[503, 593])
    np.testing.assert_array_equal(before["beta"], after["beta"])
    np.testing.assert_allclose(before["residual"], after["residual"], equal_nan=True)
    measured = statistics(before, original)
    assert measured["times"].tolist() == [593]
    assert measured["allowed"][0, 0]


def test_full_year_unknown_onset_and_weak_excitation_abstention():
    original = inputs(simulate(161160, "stable"))
    measured = statistics(statistical_profiles(original, "rolling"), original)
    assert len(measured["times"]) == 252
    assert measured["times"][0] == 593 and measured["times"][-1] == 844
    assert measured["allowed"][:, 0].mean() > 0.9
    weak = inputs(simulate(161160, "weak_excitation"))
    unsupported = statistics(statistical_profiles(weak, "rolling"), weak)
    assert not unsupported["allowed"][:, 0].any()


def test_alert_channels_do_not_credit_risk_change_as_mean_detection():
    measured = {
        "times": np.arange(10),
        "score": np.column_stack((np.zeros(10), np.ones(10) * 10)),
        "allowed": np.ones((10, 2), bool),
    }
    threshold = np.array([1.0, 1.0])
    assert not len(alerts(measured, threshold, channel=0))
    assert len(alerts(measured, threshold, channel=1)) == 1
    assert len(alerts(measured, threshold)) == 1
