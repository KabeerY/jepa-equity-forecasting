"""Constructed issued-history clocks and monitoring policies."""

import numpy as np

from behavior_completion.data import source_view
from behavior_completion.monitoring import (
    ISSUES,
    TIMES,
    statistic,
    synthetic_view,
    warmed_panel,
)


def test_both_comparison_histories_have_fully_warmed_loading_channels():
    view, _ = synthetic_view(141162, "stable", source_view().normalization)
    assert min(TIMES) >= 378
    for issue in (int(ISSUES[0]), int(ISSUES[0] - 60)):
        h = view.history(issue, "R", [0])
        assert h["stock_mask"][0, :, 4:7].all()


def test_planted_change_does_not_affect_pre_onset_physical_prefix():
    norm = source_view().normalization
    stable, _ = synthetic_view(141163, "stable", norm)
    changed, onset = synthetic_view(141163, "issuer_equity_change", norm)
    np.testing.assert_array_equal(
        stable.arrays["stock"][:onset], changed.arrays["stock"][:onset]
    )
    np.testing.assert_array_equal(
        stable.arrays["context"][:onset], changed.arrays["context"][:onset]
    )


def test_missing_quotes_do_not_become_observed_zero_returns_or_price_carries():
    norm = source_view().normalization
    stable, _ = synthetic_view(141164, "stable", norm)
    missing, _ = synthetic_view(141164, "missingness", norm)
    observed = np.isfinite(missing.arrays["stock"][:, 0, 0])
    assert observed.sum() < len(observed)
    assert np.isnan(missing.arrays["close"][~observed]).all()
    np.testing.assert_array_equal(
        missing.arrays["close"][observed], stable.arrays["close"][observed]
    )


def test_monitor_statistic_has_no_future_or_onset_dependency():
    rng = np.random.default_rng(141165)
    values = rng.normal(size=(4, 51, 3))
    a = statistic(values, np.zeros(3), np.eye(3))
    values[:, 30:] *= 100
    b = statistic(values, np.zeros(3), np.eye(3))
    np.testing.assert_array_equal(a[:, :30], b[:, :30])


def test_common_change_cancels_for_the_fixed_relative_peer_basket():
    _, a, onset = warmed_panel(141166, "stable")
    _, b, same = warmed_panel(141166, "common_change")
    assert onset == same
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)
