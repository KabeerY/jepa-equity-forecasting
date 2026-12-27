from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from .data import RevisionData


class TrainScaler:
    """Drop training-constant columns; unseen mask changes remain visible in audit metadata."""

    def fit(self, x: np.ndarray) -> TrainScaler:
        self.mean = x.mean(axis=0, dtype=np.float64)
        std = x.std(axis=0, dtype=np.float64)
        self.keep = std > 1e-10
        self.scale = np.where(self.keep, std, 1)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x[:, self.keep] - self.mean[self.keep]) / self.scale[self.keep]).astype(np.float32)


def raw_histories(data: RevisionData) -> np.ndarray:
    values, observed = data.history(np.arange(len(data.origins)))
    return np.concatenate(
        [values.reshape(len(values), -1), (~observed).reshape(len(values), -1)], axis=1
    ).astype(np.float32)


def summary_histories(data: RevisionData) -> np.ndarray:
    values, observed = data.history(np.arange(len(data.origins)))
    columns = []
    for window in data.config["baseline"]["summary_windows"]:
        window = min(window, values.shape[1])
        x, mask = values[:, -window:], observed[:, -window:]
        count = mask.sum(axis=1)
        mean = (x * mask).sum(axis=1) / np.maximum(count, 1)
        variance = (((x - mean[:, None]) ** 2) * mask).sum(axis=1) / np.maximum(count, 1)
        columns.extend([mean, np.sqrt(variance), count / window])
    columns.extend([values[:, -1], (~observed[:, -1]).astype(np.float32)])
    return np.concatenate(columns, axis=1).astype(np.float32)


class FeatureBank:
    """Every fitted transform sees fit origins only; context arrives through a separate view."""

    def __init__(self, data: RevisionData):
        self.data = data
        self.fit_ids = data.split_ids("fit")
        if len(self.fit_ids) < 20:
            raise ValueError("At least 20 eligible fit origins are required")
        self.scalers: dict[str, TrainScaler] = {}
        self.views: dict[str, np.ndarray] = {}
        self.pca: PCA | None = None
        update = np.concatenate([data.updates, ~data.update_observed], axis=1).astype(np.float32)
        self.update = self._scale("update", update)

    def _scale(self, key: str, x: np.ndarray) -> np.ndarray:
        scaler = TrainScaler().fit(x[self.fit_ids])
        self.scalers[key] = scaler
        return scaler.transform(x)

    def base(self, family: str) -> np.ndarray:
        if family in self.views:
            return self.views[family]
        if family == "summary":
            self.views[family] = self._scale(family, summary_histories(self.data))
        elif family == "raw":
            self.views[family] = self._scale(family, raw_histories(self.data))
        elif family == "pca":
            raw = self.base("raw")
            components = min(
                self.data.config["baseline"]["pca_components"], len(self.fit_ids) - 1, raw.shape[1]
            )
            self.pca = PCA(
                n_components=components,
                svd_solver="randomized",
                random_state=self.data.config["baseline"]["seed"],
            )
            self.pca.fit(raw[self.fit_ids])
            self.views[family] = self._scale(family, self.pca.transform(raw))
        else:
            raise ValueError(f"Unknown feature family: {family}")
        return self.views[family]

    def design(self, name: str) -> np.ndarray:
        family, mode = name.split("_")
        x = self.base(family)
        if mode == "initial":
            return x
        if mode == "updated":
            return np.concatenate([x, self.update], axis=1)
        if mode not in {"interaction", "shuffled"}:
            raise ValueError(f"Unknown update mode: {mode}")
        update = self.update
        if mode == "shuffled":
            # Training-only placebo, within each year to preserve broad changes in update scale.
            update = update.copy()
            rng = np.random.default_rng(self.data.config["baseline"]["seed"])
            years = self.data.rows.session.dt.year.to_numpy()
            for year in np.unique(years[self.fit_ids]):
                ids = self.fit_ids[years[self.fit_ids] == year]
                update[ids] = self.update[rng.permutation(ids)]
        interactions = (x[:, :, None] * update[:, None, :]).reshape(len(x), -1)
        interactions = self._scale(name, interactions)
        return np.concatenate([x, update, interactions], axis=1)

    def state(self) -> dict:
        """Persist transforms, not a pickled copy of the whole dataset."""
        return {
            "scalers": self.scalers,
            "pca": self.pca,
            "fit_origin_count": len(self.fit_ids),
            "protocol": self.data.config,
        }


def ewma_scale(data: RevisionData) -> np.ndarray:
    x, _ = data.history(np.arange(len(data.origins)))
    x = x[:, :, : len(data.config["target_assets"])]
    decay = 1 - 2 / (data.config["baseline"]["ewma_span"] + 1)
    weights = decay ** np.arange(x.shape[1] - 1, -1, -1)
    weights /= weights.sum()
    # An ex-ante risk forecast: no update-session or target-window returns enter this estimate.
    variance = (np.square(x) * weights[None, :, None]).sum(axis=1)
    return np.sqrt(np.maximum(variance, 1e-12) * data.config["target_sessions"])


def fit_correlations(targets: np.ndarray, scale: np.ndarray, rank: int) -> tuple[np.ndarray, ...]:
    covariance = LedoitWolf().fit(targets / scale).covariance_
    std = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(std, std)
    eigenvalues, vectors = np.linalg.eigh(correlation)
    rank = min(rank, len(correlation) - 1)
    low_rank = vectors[:, -rank:] * np.maximum(eigenvalues[-rank:] - 1, 0)
    low_rank = low_rank @ vectors[:, -rank:].T
    factor = low_rank + np.diag(np.maximum(1 - np.diag(low_rank), 1e-8))
    std = np.sqrt(np.diag(factor))
    return correlation, factor / np.outer(std, std)


@dataclass
class NormalForecast:
    mean: np.ndarray
    sigma: np.ndarray

    def quantiles(self, levels: np.ndarray) -> np.ndarray:
        return self.mean[:, :, None] + self.sigma[:, :, None] * norm.ppf(levels)


class DistributionRidge:
    """Matched mean and future realized-variance heads with an approximate Gaussian law.

    The variance target contains only new target-window returns. A fit-only smearing
    factor reverses log-target bias; held-out calibration is deliberately not applied.
    """

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        realized_variance: np.ndarray,
        target_scale: np.ndarray,
        penalty: float,
    ) -> DistributionRidge:
        self.target_scale = target_scale
        self.n_assets = y.shape[1]
        log_variance = np.log(np.maximum(realized_variance / target_scale**2, 1e-8))
        targets = np.concatenate([y / target_scale, log_variance], axis=1)
        self.model = Ridge(alpha=penalty * len(x), solver="cholesky")
        self.model.fit(x, targets)
        fitted_log_variance = self.model.predict(x)[:, self.n_assets :]
        self.smearing = np.mean(
            np.exp(np.clip(log_variance - fitted_log_variance, -20, 20)), axis=0
        )
        self.log_bounds = (log_variance.min(axis=0) - 2, log_variance.max(axis=0) + 2)
        return self

    def predict(self, x: np.ndarray) -> NormalForecast:
        predicted = self.model.predict(x)
        log_variance = np.clip(predicted[:, self.n_assets :], *self.log_bounds)
        sigma = np.sqrt(np.exp(log_variance) * self.smearing) * self.target_scale
        return NormalForecast(
            predicted[:, : self.n_assets] * self.target_scale,
            np.maximum(sigma, self.target_scale * 1e-3),
        )
