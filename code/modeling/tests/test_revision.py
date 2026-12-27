from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from worldline_models.revision.baselines import (
    DistributionRidge,
    FeatureBank,
    ewma_scale,
    fit_correlations,
)
from worldline_models.revision.data import build_data, load_data, prepare
from worldline_models.revision.experiment import run_baselines
from worldline_models.revision.metrics import (
    normal_crps,
    paired_block_interval,
    pinball,
    query_distribution,
)


def test_exact_disjoint_target_and_history_cutoff(source):
    frame, config, sessions = source
    data = build_data(frame, config)
    sample = 50
    i = data.origins[sample]
    price = frame.loc[frame.ticker == "SPY"].set_index("date").adj_close
    expected = price.loc[sessions[i + 6]] / price.loc[sessions[i + 1]] - 1
    returns = np.diff(np.log(price.loc[sessions[i + 1 : i + 7]].to_numpy()))
    assert data.targets[sample, 0] == pytest.approx(expected)
    assert data.future_variance[sample, 0] == pytest.approx(np.square(returns).sum())
    assert len(returns) == 5
    altered = frame.copy()
    altered.loc[altered.date > sessions[i + 1], "adj_close"] *= 1.5
    changed = build_data(altered, config)
    np.testing.assert_array_equal(
        data.history(np.array([sample]))[0], changed.history(np.array([sample]))[0]
    )
    np.testing.assert_array_equal(data.updates[sample], changed.updates[sample])
    assert changed.targets[sample, 0] != data.targets[sample, 0]
    # Even the target-ETF update-session prices are withheld from both input views.
    target_update = frame.ticker.isin(config["target_assets"]) & (frame.date == sessions[i + 1])
    altered.loc[target_update, "adj_close"] *= 1.2
    changed = build_data(altered, config)
    np.testing.assert_array_equal(
        data.history(np.array([sample]))[0], changed.history(np.array([sample]))[0]
    )
    np.testing.assert_array_equal(data.updates[sample], changed.updates[sample])


def test_missing_dates_do_not_compress_horizon_or_forward_fill(source):
    frame, config, sessions = source
    frame = frame.loc[~((frame.ticker == "^VIX3M") & (frame.date == sessions[60]))]
    data = build_data(frame, config)
    mask_position = config["update_assets"].index("^VIX3M")
    for origin in (59, 60):
        row = np.flatnonzero(data.origins == origin)[0]
        assert not data.update_observed[row, mask_position]
        assert data.updates[row, mask_position] == 0  # Placeholder accompanied by false mask.
        assert data.rows.iloc[row].target_end == sessions[origin + 6]
    # A missing target constituent drops affected origins, never stretches the return horizon.
    frame = frame.loc[~((frame.ticker == "SPY") & (frame.date == sessions[60]))]
    missing = build_data(frame, config)
    assert 59 not in missing.origins
    assert missing.audit["excluded_origins"]["missing_future_target_prices"] > 0


def test_source_duplicates_invalid_prices_and_non_sessions(source):
    frame, config, _ = source
    with pytest.raises(ValueError, match="Duplicate"):
        build_data(pd.concat([frame, frame.iloc[:1]]), config)
    extra = pd.DataFrame(
        {
            "ticker": ["SPY", "^VIX3M"],
            "date": pd.to_datetime(["2009-01-03", "2012-01-03"]),
            "adj_close": [100, 20],
        }
    )
    data = build_data(pd.concat([frame, extra]), config)
    assert {r["reason"] for r in data.audit["excluded_source_rows"]} == {
        "outside_calendar",
        "after_snapshot",
    }
    frame.loc[0, "adj_close"] = 0
    with pytest.raises(ValueError, match="Nonpositive"):
        build_data(frame, config)


def test_maturity_purged_and_close_times_respected(source):
    frame, config, _ = source
    data = build_data(frame, config)
    for split, (_, end) in config["splits"].items():
        rows = data.rows.loc[data.rows.split == split]
        assert (rows.target_end <= pd.Timestamp(end)).all()
    assert (data.rows.initial_issue_utc > data.rows.initial_close_utc).all()
    assert (data.rows.revision_issue_utc > data.rows.revision_close_utc).all()
    assert set(data.rows.initial_issue_utc.dt.hour) == {22, 23}  # DST included.
    # 2009 day after Thanksgiving is an early close, while issue remains 18:00 New York.
    early = data.rows.loc[data.rows.session == "2009-11-27"].iloc[0]
    assert early.initial_close_utc.hour == 18
    assert early.initial_issue_utc.hour == 23


def test_transform_training_does_not_read_later_values(source):
    frame, config, _ = source
    original = build_data(frame, config)
    altered = copy.deepcopy(original)
    fit_end = original.origins[original.split_ids("fit")].max()
    altered.values[fit_end + 1 :] *= 3
    changed_ids = np.flatnonzero(altered.rows.split.to_numpy() != "fit")
    altered.updates[changed_ids] += 1
    altered.targets[changed_ids] *= 100
    a, b = FeatureBank(original), FeatureBank(altered)
    a.design("pca_interaction")
    b.design("pca_interaction")
    for key in a.scalers:
        np.testing.assert_allclose(a.scalers[key].mean, b.scalers[key].mean)
        np.testing.assert_allclose(a.scalers[key].scale, b.scalers[key].scale)
    np.testing.assert_allclose(a.pca.components_, b.pca.components_)


def test_metrics_and_dependence_change_keep_marginals():
    loss = pinball(np.array([[1.0]]), np.array([[[0.0, 2.0]]]), np.array([0.25, 0.75]))
    np.testing.assert_allclose(loss, [[[0.25, 0.25]]])
    assert normal_crps(np.array([0]), np.array([0]), np.array([1]))[0] == pytest.approx(
        (np.sqrt(2) - 1) / np.sqrt(np.pi)
    )
    mean, sigma = np.zeros((1, 2)), np.ones((1, 2))
    weights = np.array([[0.5, 0.5], [0.5, -0.5]])
    _, independent = query_distribution(mean, sigma, np.eye(2), weights)
    _, correlated = query_distribution(mean, sigma, np.array([[1, 0.8], [0.8, 1]]), weights)
    assert correlated[0, 0] > independent[0, 0]
    assert correlated[0, 1] < independent[0, 1]


def test_factor_covariance_psd_and_same_diagonal(source):
    frame, config, _ = source
    data = build_data(frame, config)
    fit = data.split_ids("fit")
    full, factor = fit_correlations(data.targets[fit], ewma_scale(data)[fit], 2)
    for corr in (full, factor):
        np.testing.assert_allclose(np.diag(corr), 1)
        assert np.linalg.eigvalsh(corr).min() > 0


def test_update_interaction_recovers_constructed_missing_information():
    rng = np.random.default_rng(233)
    exposure = rng.normal(size=(2400, 1))
    update = rng.normal(size=(2400, 1))
    target = exposure * update + rng.normal(0, 0.1, size=(2400, 1))
    additive = np.concatenate([exposure, update], axis=1)
    interaction = np.concatenate([additive, exposure * update], axis=1)
    rv = np.ones_like(target)
    errors = []
    for x in (additive, interaction):
        model = DistributionRidge().fit(x[:1800], target[:1800], rv[:1800], np.ones(1), 0.001)
        errors.append(np.square(model.predict(x[1800:]).mean - target[1800:]).mean())
    assert errors[1] < 0.03 and errors[0] > 0.7
    # With no information in the update, the same interaction should not invent predictive skill.
    null = rng.normal(size=(2400, 1))
    model = DistributionRidge().fit(interaction[:1800], null[:1800], rv[:1800], np.ones(1), 0.1)
    assert np.square(model.predict(interaction[1800:]).mean - null[1800:]).mean() > 0.8


def test_bootstrap_keeps_calendar_gaps_and_exact_pairing():
    ids = np.r_[np.arange(50), np.arange(80, 140)]
    result = paired_block_interval(np.full(len(ids), -0.02), ids, 20, 100, 1)
    assert result["low_95"] == pytest.approx(-0.02)
    assert result["high_95"] == pytest.approx(-0.02)
    assert result["block_sessions"] == 20
    with pytest.raises(ValueError, match="unique"):
        paired_block_interval(np.ones(3), np.array([0, 0, 1]), 2, 10, 1)


def test_end_to_end_artifacts_calibration_excluded_and_safe_resume(source, tmp_path):
    frame, config, _ = source
    source_file = tmp_path / "prices.parquet"
    frame.to_parquet(source_file)
    config["source"] = "prices.parquet"
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    dataset, output = tmp_path / "dataset", tmp_path / "run"
    prepare(config_file, tmp_path, dataset)
    loaded = load_data(dataset)
    assert len(loaded.origins) > 100
    with pytest.raises(FileExistsError):
        prepare(config_file, tmp_path, dataset)
    result = run_baselines(dataset, output, allow_exploratory=True, threads=1)
    assert result["manifest"]["status"] == "complete"
    assert result["manifest"]["calibration_scored"] is False
    assert result["manifest"]["reserved_calibration_origins"] > 0
    forecasts = pd.read_parquet(output / "summary_updated/forecasts.parquet")
    assert set(forecasts.split) == {"selection", "diagnostic"}
    full = pd.read_parquet(output / "ewma/forecasts.parquet")
    factor = pd.read_parquet(output / "factor_ewma/forecasts.parquet")
    np.testing.assert_allclose(
        full[["mean", "sigma", "q0.1", "q0.9"]], factor[["mean", "sigma", "q0.1", "q0.9"]]
    )
    assert (output / "summary_updated/regime_scores.parquet").exists()
    with pytest.raises(FileExistsError):
        run_baselines(dataset, output, allow_exploratory=True)
    result = run_baselines(dataset, output, allow_exploratory=True, resume=True, threads=1)
    assert result["manifest"]["status"] == "complete"
    with pytest.raises(ValueError, match="Resume rejected"):
        run_baselines(dataset, output, allow_exploratory=False, resume=True)
    protocol = json.loads((dataset / "protocol.json").read_text())
    protocol["history_sessions"] = 9
    (dataset / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="protocol hash"):
        load_data(dataset)
