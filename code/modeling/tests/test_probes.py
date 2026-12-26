from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from worldline_models.probes import build_current_state_targets, representation_probes


def _stock_dataset() -> SimpleNamespace:
    names = (
        "realized_volatility_20d",
        "cross_section_return_rank_1d",
        "drawdown_20d",
        "beta_to_spy_60d",
        "cross_section_momentum_rank",
        "cross_section_liquidity_rank",
        "residual_volatility_60d",
        "fund_operating_margin",
    )
    sessions = 80
    tickers = 4
    session_index = np.tile(np.arange(sessions), tickers)
    ticker_codes = np.repeat(np.arange(tickers), sessions)
    dates = np.datetime64("2019-01-01") + session_index.astype("timedelta64[D]")
    time = session_index.astype(np.float32) / sessions
    entity = ticker_codes.astype(np.float32) / tickers
    values = np.column_stack(
        [
            time + 0.1 * entity,
            entity - 0.2 * time,
            -time + 0.05 * entity,
            0.5 * entity + 0.1 * time,
            entity + 0.3 * time,
            -entity + 0.2 * time,
            0.8 * time + 0.2 * entity,
            0.4 * entity,
        ]
    ).astype(np.float32)
    missing = np.zeros_like(values, dtype=bool)
    missing[::7, -1] = True
    values[missing] = 0.0
    return SimpleNamespace(
        domain="stock",
        ontology=SimpleNamespace(names=names),
        values=values,
        missing=missing,
        dates=dates,
        ticker_codes=ticker_codes,
    )


def test_current_state_targets_preserve_natural_absence() -> None:
    dataset = _stock_dataset()
    targets = build_current_state_targets(dataset)

    assert "current_beta_state" in targets
    assert "current_operating_margin_state" in targets
    assert np.isnan(targets["current_operating_margin_state"][::7]).all()


def test_representation_probes_report_current_and_raw_pca_baselines() -> None:
    dataset = _stock_dataset()
    row_indices = np.arange(len(dataset.values))
    latents = np.column_stack(
        [dataset.values[:, :4], dataset.values[:, :4] ** 2]
    ).astype(np.float32)

    result = representation_probes(
        latents,
        row_indices,
        dataset,
        horizon=5,
        train_end="2019-02-20",
    )

    assert np.isfinite(result["mean_r2"])
    assert np.isfinite(result["current_state"]["mean_r2"])
    assert set(result["baselines"]) == {"raw_features", "pca_raw_features"}
    assert np.isfinite(result["baselines"]["raw_features"]["mean_r2"])
    assert np.isfinite(result["baselines"]["pca_raw_features"]["mean_r2"])
