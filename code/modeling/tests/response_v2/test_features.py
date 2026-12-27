from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from worldline_models.response_v2.features import compile_features, panel_from_frame
from worldline_models.response_v2.transforms import FittedTransforms, fit_transforms
from worldline_models.response_v2.windows import (
    CapitalStep,
    ClaimMark,
    DistributedClaim,
    SessionClock,
)


@pytest.fixture(scope="module")
def prices():
    clock = SessionClock()
    days = clock.span("2018-01-02", "2019-12-31")
    names = ("FIXTURE_A", "FIXTURE_B", "FIXTURE_SPY", "FIXTURE_TLT", "FIXTURE_HYG", "FIXTURE_LQD")
    rng = np.random.default_rng(61112011)
    r = rng.normal(0, 0.005, (len(days), len(names)))
    close = 100 * np.cumprod(1 + r, axis=0)
    records = []
    for t, day in enumerate(days):
        for n, name in enumerate(names):
            records.append(
                dict(
                    session=day,
                    security_id=name,
                    open=close[t, n],
                    high=close[t, n] * 1.001,
                    low=close[t, n] * 0.999,
                    close=close[t, n],
                    volume=1e6,
                    split_ratio=1.0,
                    available_at=(
                        pd.Timestamp(clock.close(day)) + pd.Timedelta(minutes=30)
                    ).isoformat(),
                )
            )
    frame = pd.DataFrame(records)
    panel = panel_from_frame(frame, names, names, clock, evidence="synthetic_fixture")
    return clock, panel, names, frame


def test_future_prices_cannot_change_admitted_history(prices):
    clock, panel, names, _ = prices
    first = compile_features(panel, names[:2], names[2:], np.array([True, False]), clock)
    changed_prices = panel.prices.copy()
    changed_prices[251:] *= 50
    second = compile_features(
        replace(panel, prices=changed_prices), names[:2], names[2:], np.array([True, False]), clock
    )
    for name, value in first.history(250).items():
        np.testing.assert_array_equal(value, second.history(250)[name])
    assert not np.array_equal(first.history(300)["values"], second.history(300)["values"])


def test_delayed_feed_retains_admitted_factor_prefix_and_quote(prices):
    clock, panel, names, _ = prices
    delayed_times = np.asarray(
        [pd.Timestamp(clock.issue(clock.shift(day, 1))).value for day in panel.sessions]
    )
    delayed = replace(
        panel, available_at=np.broadcast_to(delayed_times[:, None], panel.splits.shape)
    )
    features = compile_features(delayed, names[:2], names[2:], np.array([True, False]), clock)
    features.source_lag = 1
    past = features.recent_factor_history(250)
    assert len(past) >= 60
    np.testing.assert_array_equal(past[-1], features.raw_factors[249])
    assert features.input_mask(250).all()
    assert not features.history(250)["mask"][:, -1].any()
    assert not features.history(250)["context_mask"][-1].any()
    assert features.history(250)["context_mask"][-2, 9:11].all()


def test_unavailable_missingness_and_ages_do_not_leak(prices):
    clock, panel, names, _ = prices
    times = panel.available_at.copy()
    times[250] = pd.Timestamp(clock.issue(panel.sessions[251])).value
    first = compile_features(
        replace(panel, available_at=times), names[:2], names[2:], np.array([True, False]), clock
    )
    altered_prices = panel.prices.copy()
    altered_prices[250] = np.nan
    second = compile_features(
        replace(panel, prices=altered_prices, available_at=times),
        names[:2],
        names[2:],
        np.array([True, False]),
        clock,
    )
    for key, value in first.history(250).items():
        np.testing.assert_array_equal(value, second.history(250)[key], err_msg=key)
    np.testing.assert_array_equal(
        first.recent_factor_history(250), second.recent_factor_history(250)
    )
    assert first.history(250)["age"][0, -1, 0] == 1


def test_market_history_export_replay_has_only_the_requested_prefix(prices, tmp_path):
    from worldline_models.response_v2.artifacts import write_json
    from worldline_models.response_v2.market_data import MarketCaseBook
    from worldline_models.response_v2.market_run import export_inputs, load_history_inputs

    clock, panel, names, _ = prices
    features = compile_features(panel, names[:2], names[2:], np.array([True, False]), clock)
    transforms = fit_transforms(
        features, np.array([True, False]), clock, formation="2018-01-02", through="2018-12-31"
    )
    active = np.ones((len(panel.sessions), 2), dtype=bool)
    cases = MarketCaseBook(
        features,
        transforms,
        np.array([True, False]),
        formation="2018-01-02",
        active=active,
        source_lag=0,
    )
    write_json(tmp_path / "inputs/fit_transforms.json", transforms.to_dict())
    export_inputs(cases, tmp_path, {"evidence": "synthetic_fixture"})
    loaded = load_history_inputs(tmp_path, panel.sessions[400])
    assert len(loaded.features.panel.sessions) == 401
    assert not hasattr(loaded, "targets") and not hasattr(loaded, "packet")
    assert cases.snapshot_hash(400) == loaded.snapshot_hash(400)
    with pytest.raises(ValueError):
        loaded.history(401)


def test_delayed_ridge_uses_the_latest_admitted_vector(prices):
    from worldline_models.response_v2.classical import _vector
    from worldline_models.response_v2.market_data import MarketCaseBook

    clock, panel, names, _ = prices
    times = np.asarray([pd.Timestamp(clock.issue(clock.shift(d, 1))).value for d in panel.sessions])
    panel = replace(panel, available_at=np.broadcast_to(times[:, None], panel.splits.shape))
    features = compile_features(panel, names[:2], names[2:], np.array([True, False]), clock)
    features.source_lag = 1
    transforms = fit_transforms(
        features, np.array([True, False]), clock, formation="2018-01-02", through="2018-12-31"
    )
    cases = MarketCaseBook(
        features,
        transforms,
        np.array([True, False]),
        formation="2018-01-02",
        active=np.ones((len(panel.sessions), 2), bool),
        source_lag=1,
    )
    vector = _vector(cases, 400)
    np.testing.assert_array_equal(vector[:, :12], cases.history(400)["values"][:, -2])
    assert np.abs(vector[:, :12]).sum() > 0


def test_heldout_issuer_cannot_change_context_peers(prices):
    clock, panel, names, _ = prices
    changed_prices = panel.prices.copy()
    changed_prices[:, 1, :4] *= np.exp(np.arange(len(panel.sessions))[:, None] * 0.001)
    first = compile_features(panel, names[:2], names[2:], np.array([True, False]), clock)
    second = compile_features(
        replace(panel, prices=changed_prices), names[:2], names[2:], np.array([True, False]), clock
    )
    np.testing.assert_array_equal(first.context, second.context)
    assert not np.allclose(first.values[:, 1], second.values[:, 1], equal_nan=True)


def test_late_child_quote_masks_values_until_available(prices):
    clock, panel, names, _ = prices
    t = 180
    action = CapitalStep(
        panel.prices[t, 0, 3],
        distributions=(DistributedClaim("CHILD", 0.25, "fixture_spin"),),
        claim_marks=(ClaimMark("CHILD", 32),),
    )
    actions = {(t, 0): action}
    late = replace(
        panel, actions=actions, action_available_at={(t, 0): panel.available_at[t + 2, 0]}
    )
    features = compile_features(late, names[:2], names[2:], np.array([True, False]), clock)
    assert not features.history(t)["mask"][0, -1, 0]
    assert features.history(t + 2)["mask"][0, -3, 0]
    modified = replace(
        late, actions={(t, 0): replace(action, claim_marks=(ClaimMark("CHILD", 999),))}
    )
    altered = compile_features(modified, names[:2], names[2:], np.array([True, False]), clock)
    for name, value in features.history(t).items():
        np.testing.assert_array_equal(value, altered.history(t)[name])


def test_reserved_year_is_removed_and_history_rewarms(prices):
    clock, _, names, frame = prices
    repeated = []
    for year in (2020, 2021, 2022):
        copy = frame.loc[frame.session.str.startswith("2019")].copy()
        # Generate an independent valid exchange-date grid rather than replacing
        # calendar years (which would accidentally move weekends into sessions).
        days = clock.span(f"{year}-01-01", f"{year}-12-31")
        base = copy.drop_duplicates("security_id").set_index("security_id")
        for day in days:
            for name in names:
                row = base.loc[name].to_dict()
                row.update(session=day, security_id=name, available_at=clock.issue(day))
                if year == 2021:
                    row["close"] = 999999
                repeated.append(row)
    panel = panel_from_frame(
        pd.DataFrame(repeated), names, names, clock, evidence="synthetic_fixture"
    )
    assert all(not day.startswith("2021") for day in panel.sessions)
    compiled = compile_features(panel, names[:2], names[2:], np.array([True, False]), clock)
    first = next(i for i, day in enumerate(panel.sessions) if day.startswith("2022"))
    h = compiled.history(first + 20)
    assert not h["mask"][:, :-21].any()
    assert not h["context_mask"][:-21].any()


def test_naive_or_impossible_availability_is_rejected(prices):
    clock, _, names, frame = prices
    bad = frame.copy()
    bad.loc[0, "available_at"] = "2018-01-02T17:00:00"
    with pytest.raises(ValueError, match="timezone"):
        panel_from_frame(bad, names, names, clock, evidence="synthetic_fixture")
    bad.loc[0, "available_at"] = "2018-01-02T10:00:00Z"
    with pytest.raises(ValueError, match="before its session"):
        panel_from_frame(bad, names, names, clock, evidence="synthetic_fixture")


def test_fit_only_units_ignore_future_and_heldout_values(prices):
    clock, panel, names, _ = prices
    allowed = np.array([True, False])
    original = compile_features(panel, names[:2], names[2:], allowed, clock)
    first = fit_transforms(original, allowed, clock, formation="2018-01-02")
    changed = panel.prices.copy()
    changed[:, 1, :4] *= np.exp(np.arange(len(panel.sessions))[:, None] * 0.002)
    future = np.asarray(panel.sessions) >= "2019-01-01"
    changed[future] *= 20
    altered = compile_features(replace(panel, prices=changed), names[:2], names[2:], allowed, clock)
    second = fit_transforms(altered, allowed, clock, formation="2018-01-02")
    assert first.to_dict() == second.to_dict()
    assert first.fit_issuer_ids == ("FIXTURE_A",)
    assert "FIXTURE_B" not in first.target_scales
    np.testing.assert_array_equal(first.scales_for(("FIXTURE_B",))[0], first.pooled_target_scales)
    assert all(clock.shift(day, 21) <= "2018-12-31" for day in first.fit_origin_sessions)


def test_saved_units_replay_and_cannot_be_mutated_through_serialization(prices):
    clock, panel, names, _ = prices
    allowed = np.array([True, False])
    features = compile_features(panel, names[:2], names[2:], allowed, clock)
    fitted = fit_transforms(features, allowed, clock, formation="2018-01-02")
    saved = fitted.to_dict()
    loaded = FittedTransforms.from_dict(saved)
    assert loaded.content_hash == fitted.content_hash
    before = fitted.content_hash
    saved["target_scales"]["FIXTURE_A"][0] *= 2
    assert fitted.content_hash == before
    with pytest.raises(ValueError):
        fitted.asset_mean[0] = 99
    np.testing.assert_array_equal(
        fitted.normalize(features.history(300))["values"],
        loaded.normalize(features.history(300))["values"],
    )
