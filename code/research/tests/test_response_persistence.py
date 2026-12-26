"""Timing, identifiability and independent-outcome checks for response persistence."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import t

from response_persistence.core import (
    ARMS,
    conditional_metrics,
    date_average,
    fit_window,
    issue_estimates,
    moving_interval,
    stage_origins,
)
from response_persistence.financial import asof_issue, matured_packet


def fixture(seed=21, days=500):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(days, 3)) * [0.01, 0.005, 0.003]
    beta = np.array([1.1, -0.4, 0.3])
    r = f @ beta + rng.normal(0, 0.002, days)
    return f, r


def test_centered_fit_recovers_response_in_physical_units():
    f, r = fixture()
    a = fit_window(f[:252], r[:252], np.array([0.01, 0.005, 0.003]))
    b = fit_window(f[:252], r[:252] + 0.02, np.array([0.01, 0.005, 0.003]))
    np.testing.assert_allclose(a.beta, b.beta, atol=1e-12)
    np.testing.assert_allclose(a.beta, [1.1, -0.4, 0.3], atol=0.12)
    assert np.linalg.eigvalsh(a.covariance).min() >= -1e-12


def test_missing_and_unexcited_history_abstains():
    f, r = fixture()
    r[:70] = np.nan
    assert fit_window(f[:252], r[:252], np.ones(3) * 0.01) is None
    f[:, 2] *= 0.001
    assert fit_window(f[252:], r[252:], np.ones(3) * 0.01) is None


def test_same_cutoff_controls_react_to_current_observations():
    f, r = fixture()
    s = issue_estimates(
        r[:312, None], f[:312], [0.01], np.array([0.01, 0.005, 0.003]), [True]
    )
    modified = r[:312].copy()
    modified[-60:] += 1.2 * f[252:312, 0]
    c = issue_estimates(
        modified[:, None], f[:312], [0.01], np.array([0.01, 0.005, 0.003]), [True]
    )
    np.testing.assert_array_equal(s["beta"][0], c["beta"][0])
    for arm in ("RECENT60", "ROLLING252", "DISCOUNTED252"):
        assert (
            c["beta"][ARMS.index(arm), 0, 0] > s["beta"][ARMS.index(arm), 0, 0] + 0.15
        )


def test_issue_adapter_is_invariant_to_future_returns_and_outcomes():
    f, r = fixture()

    class Raw:
        def history(self, issue, length):
            assert issue == 400 and length == 313
            rr = r[issue - 312 : issue + 1].copy()
            ff = f[issue - 312 : issue + 1].copy()
            mask = np.ones((1, 313, 1), bool)
            mask[:, -1] = False
            cm = np.ones((313, 3), bool)
            cm[-1] = False
            return dict(
                mask=mask, raw_returns=rr[None], context_mask=cm, raw_factors=ff
            )

    class Data:
        raw = Raw()
        stats = {"factor_scale": [0.01, 0.005, 0.003]}

        def features(self, issue):
            return {"scale": np.array([0.01]), "present": np.array([True])}

        def targets(self, *_):
            raise AssertionError("Outcome access from issue-time computation")

    a = asof_issue(Data(), 400)
    r[400:] = 999
    f[400:] = 999
    b = asof_issue(Data(), 400)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_sixty_session_maturity_is_purged_before_stage_boundary():
    dates = tuple(str(x) for x in np.busday_offset("2010-01-04", np.arange(800)))
    ids = stage_origins(dates, dates[350], dates[600])
    assert ids[0] == 350 and ids[-1] == 539
    assert all(dates[i + 61] <= dates[600] for i in ids)
    assert not any(i + 61 > 600 for i in ids)


def test_late_outcome_is_rejected_before_any_price_read():
    d = SimpleNamespace(sessions=tuple(str(i) for i in range(100)))
    with pytest.raises(ValueError, match="not matured"):
        matured_packet(d, 45, "99")


def test_unknown_child_claim_is_not_spliced_into_a_later_price():
    dates = tuple(f"{i:03}" for i in range(100))

    class Stocks:
        active = np.ones((100, 1), bool)

        def path_returns(self, *_):
            raise ValueError("missing_child_mark")

        def value(self, start, end, j):
            if end >= 25:
                raise ValueError("missing_child_mark")
            return 100 + end

    raw = SimpleNamespace(
        raw_factors=np.ones((100, 3)) * 0.01,
        issue_times=np.arange(100),
        context_available_at=np.zeros((100, 3)),
        available_at=np.zeros((100, 1, 1)),
    )
    d = SimpleNamespace(
        sessions=dates, stocks=Stocks(), raw=raw, asset_ids=["original"]
    )
    returns, _, valid = matured_packet(d, 20, "099")
    assert np.isfinite(returns[0, :4]).all()
    assert not valid[0, 4:].any()


def test_common_risk_log_score_matches_student_density():
    f = np.zeros((60, 3))
    r = np.linspace(-0.04, 0.04, 60)[None]
    sigma = np.array([0.012])
    scores, valid = conditional_metrics(
        np.zeros((1, 1, 3)), sigma, r, f, np.ones((1, 60), bool), np.zeros(3)
    )
    expected = -t.logpdf(r[0, :30], df=7, scale=sigma[0] * np.sqrt(5 / 7)).mean()
    assert scores[0, 0, 0, 0] == pytest.approx(expected)
    assert valid.all()


def test_change_improves_both_independent_future_windows_only_when_present():
    f, r = fixture(days=60)
    true = np.array([1.1, -0.4, 0.3])
    beta = np.stack([np.zeros((1, 3)), true[None]])
    good, _ = conditional_metrics(
        beta, np.array([0.01]), r[None], f, np.ones((1, 60), bool), np.zeros(3)
    )
    assert (good[1, 0, :, 0] < good[0, 0, :, 0]).all()
    stable, _ = conditional_metrics(
        beta,
        np.array([0.01]),
        np.zeros((1, 60)),
        f,
        np.ones((1, 60), bool),
        np.zeros(3),
    )
    assert (stable[1, 0, :, 0] > stable[0, 0, :, 0]).all()


def test_disjoint_windows_and_missing_targets_stay_separate():
    r = np.zeros((2, 60))
    r[0, 30:] = 0.1
    mask = np.ones((2, 60), bool)
    mask[1, 30:38] = False
    s, v = conditional_metrics(
        np.zeros((1, 2, 3)), np.ones(2) * 0.01, r, np.zeros((60, 3)), mask, np.zeros(3)
    )
    assert s[0, 0, 1, 0] > s[0, 0, 0, 0]
    assert v[1].tolist() == [True, False]


def test_date_aggregation_uses_common_support_and_equal_issuers():
    values = np.arange(2 * 2 * 3 * 2 * 4).reshape(2, 2, 3, 2, 4).astype(float)
    mask = np.ones((2, 3, 2), bool)
    mask[:, 2] = False
    out = date_average(values, mask, np.ones(3, bool))
    np.testing.assert_allclose(out, values[:, :, :2].mean(2))


def test_blocks_do_not_cross_calendar_gaps():
    origins = np.r_[np.arange(100), np.arange(300, 400)]
    out = moving_interval(np.ones(200) * -0.01, origins, length=60, draws=50)
    assert out["eligible_block_starts"] == 82
    np.testing.assert_allclose(out["interval95"], [-0.01, -0.01])


def test_simulated_common_shift_cancels_in_fixed_peer_comparison():
    from response_persistence.simulate import panel

    stats = {"factor_scale": [0.01, 0.005, 0.003], "pooled_scale": 0.02}
    f, r, onset = panel(stats, 33, "stable")
    ff, common, onset2 = panel(stats, 33, "common_slope")
    np.testing.assert_array_equal(f, ff)
    assert onset == onset2
    np.testing.assert_allclose(r, common, atol=1e-15)
    _, issuer, _ = panel(stats, 33, "issuer_slope")
    np.testing.assert_allclose(
        issuer[onset:] - r[onset:], 0.45 * f[onset:, 0], atol=1e-15
    )


def test_unknown_onset_monitoring_does_not_read_future_values():
    from response_persistence.simulate import monitor, panel, ISSUES

    stats = {"factor_scale": [0.01, 0.005, 0.003], "pooled_scale": 0.02}
    f, r, _ = panel(stats, 34, "stable")
    a, _ = monitor(f, r, np.array(stats["factor_scale"]))
    f[401:] = 999
    r[401:] = 999
    b, _ = monitor(f, r, np.array(stats["factor_scale"]))
    np.testing.assert_allclose(a[ISSUES <= 401], b[ISSUES <= 401])
