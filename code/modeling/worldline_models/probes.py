from __future__ import annotations

import math

import numpy as np
from sklearn.decomposition import PCA

from worldline_models.data import FeatureDataset
from worldline_models.diagnostics import chronological_ridge_probe


def _future(values: np.ndarray, groups: np.ndarray, dates: np.ndarray, horizon: int) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float32)
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        indices = indices[np.argsort(dates[indices])]
        if len(indices) > horizon:
            result[indices[:-horizon]] = values[indices[horizon:]]
    return result


def build_probe_targets(dataset: FeatureDataset, horizon: int) -> dict[str, np.ndarray]:
    index = {name: position for position, name in enumerate(dataset.ontology.names)}
    groups = dataset.ticker_codes if dataset.domain == "stock" else np.zeros(len(dataset))
    values = dataset.values
    if dataset.domain == "stock":
        future_volatility = _future(
            values[:, index["realized_volatility_20d"]], groups, dataset.dates, horizon
        )
        future_relative_rank = _future(
            values[:, index["cross_section_return_rank_1d"]], groups, dataset.dates, horizon
        )
        future_drawdown = _future(values[:, index["drawdown_20d"]], groups, dataset.dates, horizon)
        beta_now = values[:, index["beta_to_spy_60d"]]
        beta_future = _future(beta_now, groups, dataset.dates, horizon * 4)
        return {
            "future_volatility_state": future_volatility,
            "future_relative_rank_state": future_relative_rank,
            "future_drawdown_state": future_drawdown,
            "future_beta_change_state": beta_future - beta_now,
        }

    future_market_volatility = _future(
        values[:, index["spy_realized_volatility_20d"]], groups, dataset.dates, horizon
    )
    future_breadth = _future(
        values[:, index["panel_breadth_positive"]], groups, dataset.dates, horizon
    )
    future_dispersion = _future(
        values[:, index["panel_return_dispersion_1d"]], groups, dataset.dates, horizon
    )
    future_rotation = _future(
        values[:, index["sector_rotation_velocity_5d"]], groups, dataset.dates, horizon
    )
    event_aftermath = _future(values[:, index["spy_log_return_5d"]], groups, dataset.dates, horizon)
    event_aftermath[values[:, index["event_present"]] <= 0] = np.nan
    return {
        "future_market_volatility_state": future_market_volatility,
        "future_breadth_state": future_breadth,
        "future_dispersion_state": future_dispersion,
        "future_sector_rotation_state": future_rotation,
        "declared_event_aftermath_state": event_aftermath,
    }


def build_current_state_targets(dataset: FeatureDataset) -> dict[str, np.ndarray]:
    """Targets that test whether an M1 latent retains current entity state.

    These are diagnostics, not extra training labels. Natural absence remains
    absent so a sparse fundamental cannot become an artificial zero target.
    """

    if dataset.domain != "stock":
        return {}
    requested = {
        "current_return_rank_state": "cross_section_return_rank_1d",
        "current_momentum_rank_state": "cross_section_momentum_rank",
        "current_liquidity_rank_state": "cross_section_liquidity_rank",
        "current_beta_state": "beta_to_spy_60d",
        "current_residual_volatility_state": "residual_volatility_60d",
        "current_operating_margin_state": "fund_operating_margin",
    }
    index = {name: position for position, name in enumerate(dataset.ontology.names)}
    targets: dict[str, np.ndarray] = {}
    for target_name, feature_name in requested.items():
        if feature_name not in index:
            continue
        position = index[feature_name]
        target = dataset.values[:, position].astype(np.float32, copy=True)
        target[dataset.missing[:, position]] = np.nan
        targets[target_name] = target
    return targets


def _probe_collection(
    inputs: np.ndarray,
    targets: dict[str, np.ndarray],
    row_indices: np.ndarray,
    dataset: FeatureDataset,
    *,
    train_end: str,
) -> dict[str, object]:
    metrics = {
        name: chronological_ridge_probe(
            inputs,
            target[row_indices],
            dataset.dates[row_indices],
            train_end=train_end,
        )
        for name, target in targets.items()
    }
    r2_values = [
        float(result["r2"])
        for result in metrics.values()
        if math.isfinite(float(result["r2"]))
    ]
    return {
        "targets": metrics,
        "mean_r2": float(np.mean(r2_values)) if r2_values else math.nan,
    }


def _raw_probe_inputs(dataset: FeatureDataset, row_indices: np.ndarray) -> np.ndarray:
    values = dataset.values[row_indices].astype(np.float32, copy=True)
    missing = dataset.missing[row_indices]
    values[missing] = 0.0
    # Missingness is information in its own right, particularly for sparse
    # filing state, so the fair raw baseline receives the mask as well.
    return np.concatenate([values, missing.astype(np.float32)], axis=1)


def _chronological_pca(
    inputs: np.ndarray,
    dates: np.ndarray,
    *,
    train_end: str,
    maximum_components: int,
) -> np.ndarray | None:
    fit = dates <= np.datetime64(train_end)
    components = min(maximum_components, inputs.shape[1], int(fit.sum()) - 1)
    if components < 1:
        return None
    model = PCA(n_components=components, svd_solver="randomized", random_state=17)
    model.fit(inputs[fit])
    return model.transform(inputs).astype(np.float32, copy=False)


def representation_probes(
    latents: np.ndarray,
    row_indices: np.ndarray,
    dataset: FeatureDataset,
    *,
    horizon: int,
    train_end: str,
) -> dict[str, object]:
    future_targets = build_probe_targets(dataset, horizon)
    future = _probe_collection(
        latents,
        future_targets,
        row_indices,
        dataset,
        train_end=train_end,
    )
    current = _probe_collection(
        latents,
        build_current_state_targets(dataset),
        row_indices,
        dataset,
        train_end=train_end,
    )

    raw_inputs = _raw_probe_inputs(dataset, row_indices)
    raw_baseline = _probe_collection(
        raw_inputs,
        future_targets,
        row_indices,
        dataset,
        train_end=train_end,
    )
    pca_inputs = _chronological_pca(
        raw_inputs,
        dataset.dates[row_indices],
        train_end=train_end,
        maximum_components=latents.shape[1],
    )
    pca_baseline = (
        _probe_collection(
            pca_inputs,
            future_targets,
            row_indices,
            dataset,
            train_end=train_end,
        )
        if pca_inputs is not None
        else {"targets": {}, "mean_r2": math.nan}
    )
    return {
        **future,
        "current_state": current,
        "baselines": {
            "raw_features": raw_baseline,
            "pca_raw_features": pca_baseline,
        },
    }
