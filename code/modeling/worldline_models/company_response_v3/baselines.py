"""Fit-only linear controls and admitted-history exposure/risk updates."""

from __future__ import annotations

import numpy as np


def design(history):
    x, m = history["stock"], history["stock_observed"]
    parts = []
    for length in (5, 20, 63, 126):
        v, mask = x[..., -length:, :4], m[..., -length:, :4]
        count = mask.sum(-2).clip(1)
        parts.extend([(np.where(mask, v, 0).sum(-2) / count), mask.mean(-2)])
    facts = np.where(history["facts_observed"], history["facts"], 0)
    parts.extend([facts, history["facts_observed"].astype(float)])
    return np.concatenate(parts, -1)


def solve(x, y, penalty=10):
    regularizer = np.eye(x.shape[-1]) * penalty
    regularizer[0, 0] = 0
    return np.linalg.solve(x.T @ x + regularizer, x.T @ y)


class Controls:
    """Parameters are learned only once from the permitted training prefix."""

    def __init__(self, data):
        self.stats = data.stats
        f = data.raw.raw_factors.copy() - np.asarray(data.stats["factor_center"])
        r = data.raw.raw_returns
        last = data.sessions.index(data.protocol["fit_through"])
        fit = np.arange(len(f)) <= last - 1  # one-session source lag
        n = len(data.asset_ids)
        self.fixed_beta = np.zeros((n, 3))
        for j in np.flatnonzero(data.fit_assets):
            ok = fit & np.isfinite(f).all(-1) & np.isfinite(r[:, j])
            x, y = f[ok], r[ok, j]
            gram = x.T @ x
            self.fixed_beta[j] = np.linalg.solve(gram + 0.05 * np.diag(np.diag(gram)), x.T @ y)
        self.fixed_beta[~data.fit_assets] = np.median(self.fixed_beta[data.fit_assets], axis=0)
        dates = data.stages["fit"]
        h = data.batch(dates)
        labels = data.labels(dates)
        allowed = h["present"] & data.fit_assets
        raw = design(h)
        self.center = raw[allowed].mean(0)
        self.scale = np.maximum(raw[allowed].std(0), 1e-4)
        z = ((raw - self.center) / self.scale).clip(-10, 10)
        _, _, v = np.linalg.svd(z[allowed], full_matrices=False)
        self.pca = v[:8].T
        self.ridge, self.pca_ridge = [], []
        for k in range(3):
            good = labels["horizon_valid"][..., k]
            y = labels["returns"][..., k][good]
            self.ridge.append(solve(np.c_[np.ones(len(y)), z[good]], y))
            self.pca_ridge.append(solve(np.c_[np.ones(len(y)), z[good] @ self.pca], y))
        # Observed-factor characteristic interactions; not a replication of latent-factor IPCA.
        chars = self.characteristics(h)
        xx, yy = [], []
        for day in range(20):
            good = labels["daily_valid"][..., day]
            factors = labels["factors"][:, day] - np.asarray(data.stats["factor_center"])
            cross = chars[..., :, None] * factors[:, None, None, :]
            xx.append(cross[good].reshape(-1, 27))
            yy.append(labels["daily"][..., day][good])
        x, y = np.concatenate(xx), np.concatenate(yy)
        # Scale factors before the L2 penalty, retaining physically interpretable loadings.
        scale = np.tile(np.asarray(data.stats["factor_scale"]), 9)
        self.characteristic_beta = np.linalg.solve(
            (x / scale).T @ (x / scale) + 10 * np.eye(27), (x / scale).T @ y
        ).reshape(9, 3) / scale.reshape(9, 3)
        good = labels["horizon_valid"]
        self.sign_base = np.array(
            [(labels["returns"][..., j][good[..., j]] > 0).mean() for j in range(3)]
        )

    def characteristics(self, history):
        observed = history["facts_observed"]
        center, scale = (
            np.asarray(self.stats["facts_center"]),
            np.asarray(self.stats["facts_scale"]),
        )
        x = np.where(observed, ((history["facts"] - center) / scale).clip(-10, 10), 0)
        return np.concatenate([np.ones((*x.shape[:-1], 1)), x, observed.astype(float)], -1)

    def model(self, arm):
        return Classical(self, arm)


class Classical:
    def __init__(self, controls, arm):
        self.controls, self.arm = controls, arm

    def forecast(self, data, h, origin, lead, f, e, seed):
        beta = h["beta"][0].astype(float).copy()
        scale = h["scale"][0].astype(float).copy()
        if self.arm == "FIXED_FACTOR":
            beta = self.controls.fixed_beta
        elif self.arm == "CHARACTERISTIC":
            beta = self.controls.characteristics(h)[0] @ self.controls.characteristic_beta
        elif self.arm == "DISCOUNTED":
            stock, mask = h["stock"][0], h["stock_observed"][0]
            factors = h["market"][0, :, :3] - np.asarray(data.stats["factor_center"])
            for j in range(len(beta)):
                ok = mask[j, :, 0] & h["market_observed"][0, :, :3].all(-1)
                if ok.sum() < 80:
                    continue
                w = np.exp2(-np.arange(125, -1, -1) / 63)[ok]
                x, y = factors[ok], stock[j, ok, 0]
                gram = x.T @ (w[:, None] * x)
                beta[j] = np.linalg.solve(gram + 0.05 * np.diag(np.diag(gram)), x.T @ (w * y))
        if self.arm in ("EWMA", "RIDGE", "PCA_RIDGE"):
            raw, valid = h["stock"][0, :, :, 0], h["stock_observed"][0, :, :, 0]
            w = np.exp2(-np.arange(125, -1, -1) / 20) * valid
            prior = data.stats["pooled_scale"] ** 2
            scale = np.sqrt((20 * prior + (w * raw**2).sum(-1)) / (20 + w.sum(-1)))
            daily = scale[None, :, None] * e
            beta = np.zeros_like(beta)
        elif self.arm == "NO_CHANGE":
            daily = np.zeros_like(e)
            beta, scale = np.zeros_like(beta), np.zeros_like(scale)
        elif self.arm == "BAYES_SHARED":
            # One coefficient draw is held fixed throughout each simulated 21-day path.
            rng = np.random.default_rng([seed, int(origin) - lead, 61113081])
            covariance = h["beta_cov"][0].astype(float)
            val, vec = np.linalg.eigh(covariance)
            root = vec * np.sqrt(np.maximum(val, 0))[:, None, :]
            normal = rng.standard_normal((len(f), len(beta), 3))
            samples = beta[None] + np.einsum("nij,snj->sni", root, normal)
            daily = np.einsum("shf,snf->snh", f - np.asarray(data.stats["factor_center"]), samples)
            daily += scale[None, :, None] * e
        elif self.arm in ("FIXED_FACTOR", "ROLLING252", "DISCOUNTED", "CHARACTERISTIC"):
            daily = np.einsum("shf,nf->snh", f - np.asarray(data.stats["factor_center"]), beta)
            daily += scale[None, :, None] * e
        else:
            raise ValueError(self.arm)
        return daily[..., lead : lead + 20].clip(-1), {"beta": beta, "scale": scale}

    def terminal(self, terminal, history):
        if self.arm not in ("RIDGE", "PCA_RIDGE"):
            return terminal
        c = self.controls
        x = ((design(history)[0] - c.center) / c.scale).clip(-10, 10)
        coefficients = c.ridge if self.arm == "RIDGE" else c.pca_ridge
        if self.arm == "PCA_RIDGE":
            x = x @ c.pca
        mean = np.stack([np.c_[np.ones(len(x)), x] @ b for b in coefficients], -1)
        # Endpoint-level linear control; shares EWMA risk/dependence draws and has no daily head.
        return (terminal + mean.clip(-0.20, 0.20)[None]).clip(-1)


ARMS = (
    "NO_CHANGE",
    "EWMA",
    "FIXED_FACTOR",
    "ROLLING252",
    "DISCOUNTED",
    "BAYES_SHARED",
    "RIDGE",
    "PCA_RIDGE",
    "CHARACTERISTIC",
)
