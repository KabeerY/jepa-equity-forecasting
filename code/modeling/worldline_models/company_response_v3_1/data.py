"""Qualified early-cohort inputs and separately matured capital outcomes for v3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..company_features_v3 import at_issue
from ..response_v2.features import compile_features
from ..response_v2.market_data import CONFIG, MarketCaseBook, load_panel
from ..response_v2.schema import digest
from ..response_v2.transforms import FittedTransforms
from ..response_v2.windows import SessionClock
from .facts import FIELDS, FactBook

HORIZONS = (1, 5, 20)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def moments(x, observed, axes):
    good = observed & np.isfinite(x)
    count = good.sum(axis=axes)
    center = np.divide(
        np.where(good, x, 0).sum(axis=axes),
        count,
        out=np.zeros_like(count, dtype=float),
        where=count > 0,
    )
    var = np.divide(
        np.where(good, (x - center) ** 2, 0).sum(axis=axes),
        count,
        out=np.ones_like(center),
        where=count > 1,
    )
    return center.tolist(), np.where(var > 1e-12, np.sqrt(var), 1).tolist()


def correlation(r, fit_assets):
    names = np.flatnonzero(fit_assets)
    local = pd.DataFrame(r[:, names]).corr(min_periods=40).fillna(0).to_numpy()
    local = 0.5 * local + 0.5 * np.eye(len(names))
    value, vector = np.linalg.eigh(local)
    local = (vector * np.maximum(value, 1e-5)) @ vector.T
    scale = np.sqrt(np.diag(local))
    local /= scale[:, None] * scale[None]
    result = np.eye(len(fit_assets))
    result[np.ix_(names, names)] = local
    return result.tolist()


class CompanyData:
    def __init__(self, project: Path, cache_dir: Path | None = None):
        self.project, self.clock = Path(project), SessionClock()
        self.protocol = json.loads((self.project / CONFIG).read_text())
        panel, self.stocks, self.gate = load_panel(self.project, self.protocol, 1)
        self.sessions = panel.sessions
        self.asset_ids, self.issuer_ids = self.stocks.security_ids, self.stocks.issuer_ids
        self.fit_assets = self.stocks.fit_names.copy()
        self.raw = compile_features(
            panel, self.asset_ids, tuple(self.protocol["factor_ids"]), self.fit_assets, self.clock
        )
        self.raw.source_lag, self.raw.active = 1, self.stocks.active
        frozen = (
            self.project
            / "artifacts/research/response_v2/market_response_2026-11-12_v1/lag1/inputs"
            / "fit_transforms.json"
        )
        transforms = FittedTransforms.from_dict(json.loads(frozen.read_text()))
        self.cases = MarketCaseBook(
            self.raw,
            transforms,
            self.fit_assets,
            formation=self.protocol["formation"],
            active=self.stocks.active,
            source_lag=1,
        )
        self.factbook = FactBook(self.project, self.issuer_ids, self.sessions, self.clock)
        self.first = self.sessions.index(self.protocol["formation"])
        source_files = [
            self.project
            / "data/processed/fundamentals"
            / "company_response_v3_original_cohort_sec_prefix_2010_2018.parquet",
            self.project / CONFIG,
            Path(__file__),
            Path(__file__).with_name("facts.py"),
            Path(__file__).parents[1] / "company_features_v3.py",
        ]
        source_files.append(
            self.project
            / "data/processed/fundamentals"
            / "company_response_v3_original_cohort_sec_prefix_2010_2018.manifest.json"
        )
        self.contract = {
            "version": "company_response_v3_1_early_v1",
            "price_gate": self.gate,
            "sources": {str(p.relative_to(self.project)): file_hash(p) for p in source_files},
            "fit_issuers": [
                i for i, ok in zip(self.issuer_ids, self.fit_assets, strict=True) if ok
            ],
            "filing_clock": (
                "filed date plus one exchange session; final-vintage cache, "
                "not historical acceptance archive"
            ),
            "facts": list(FIELDS),
            "reserve": [2021],
            "later_data_gate_passed": False,
        }
        self.version_hash = digest(self.contract)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir and (self.cache_dir / "manifest.json").exists():
            manifest = json.loads((self.cache_dir / "manifest.json").read_text())
            if manifest["contract_hash"] != self.version_hash:
                raise ValueError(
                    "Feature cache source/code contract changed; use a new version directory"
                )
            self.arrays = {}
            for name, row in manifest["arrays"].items():
                path = self.cache_dir / (name + ".npy")
                if file_hash(path) != row["sha256"]:
                    raise ValueError("Feature array hash mismatch: " + name)
                self.arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
            self.stats = manifest["stats"]
        else:
            self.arrays = self._materialize()
            self.stats = self._fit_stats()
            if self.cache_dir:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                manifest = {
                    "contract_hash": self.version_hash,
                    "contract": self.contract,
                    "stats": self.stats,
                    "arrays": {},
                }
                for name, value in self.arrays.items():
                    path = self.cache_dir / (name + ".npy")
                    np.save(path, value, allow_pickle=False)
                    manifest["arrays"][name] = {
                        "shape": list(value.shape),
                        "sha256": file_hash(path),
                    }
                (self.cache_dir / "manifest.json").write_text(
                    json.dumps(manifest, sort_keys=True, indent=2) + "\n"
                )
        self.stages = {}
        for stage in ("fit", "select", "calibrate", "score"):
            start, end = (
                (self.protocol["formation"], self.protocol["fit_through"])
                if stage == "fit"
                else self.protocol[stage]
            )
            cutoff = int(
                pd.Timestamp(
                    self.clock.issue(
                        self.clock.calendar.date_to_session(
                            pd.Timestamp(end), direction="previous"
                        ).strftime("%Y-%m-%d")
                    )
                ).value
            )
            origins = []
            for t in range(self.first + 1, len(self.sessions) - 20):
                if (
                    not start <= self.sessions[t] <= end
                    or self.clock.shift(self.sessions[t], 21) > end
                ):
                    continue
                if stage != "fit" and self.sessions[t - 1] <= self.protocol["fit_through"]:
                    continue
                valid = self.arrays["horizon_valid"][t] & (self.arrays["available_at"][t] <= cutoff)
                valid &= self.arrays["present"][t, :, None] & self.arrays["present"][t - 1, :, None]
                if valid[self.fit_assets].any():
                    origins.append(t)
            self.stages[stage] = np.asarray(origins, dtype=np.int64)

    def _materialize(self):
        t, n = len(self.sessions), len(self.asset_ids)
        layout = {
            "stock": ((n, 126, 8), np.float32),
            "stock_observed": ((n, 126, 8), bool),
            "stock_age": ((n, 126, 8), np.uint16),
            "market": ((126, 6), np.float32),
            "market_observed": ((126, 6), bool),
            "market_age": ((126, 6), np.uint16),
            "facts": ((n, 4), np.float32),
            "facts_observed": ((n, 4), bool),
            "facts_age": ((n, 4), np.float32),
            "beta": ((n, 3), np.float32),
            "scale": ((n,), np.float32),
            "beta_cov": ((n, 3, 3), np.float32),
            "present": ((n,), bool),
            "counts": ((n,), np.uint16),
            "daily": ((n, 20), np.float64),
            "daily_valid": ((n, 20), bool),
            "factors": ((20, 3), np.float64),
            "horizon_valid": ((n, 3), bool),
            "returns": ((n, 3), np.float64),
            "available_at": ((n, 3), np.int64),
        }
        arrays = {
            name: np.zeros((t, *shape), dtype=dtype) for name, (shape, dtype) in layout.items()
        }
        arrays["available_at"][:] = np.iinfo(np.int64).max
        panel = self.raw.panel
        for issue in range(self.first, t):
            h = at_issue(self.raw, issue)
            for name in ("stock", "stock_observed", "market", "market_observed"):
                arrays[name][issue] = getattr(h, name)
            arrays["stock_age"][issue], arrays["market_age"][issue] = (
                h.stock_age_sessions,
                h.market_age_sessions,
            )
            facts, masks, ages, _ = self.factbook.at_issue(issue)
            arrays["facts"][issue], arrays["facts_observed"][issue], arrays["facts_age"][issue] = (
                facts,
                masks,
                ages,
            )
            arrays["present"][issue] = self.cases.present(issue)
            # Latest actually observed exposure, not the hidden issue-date source row.
            for j in range(n):
                idx = np.flatnonzero(h.stock_observed[j, :, 4])
                if len(idx):
                    latest = int(idx[-1])
                    arrays["beta"][issue, j] = h.stock[j, latest, 4:7]
                    arrays["scale"][issue, j] = h.stock[j, latest, 7]
                    arrays["counts"][issue, j] = h.factor_counts[j, latest]
            hist = self.raw.history(issue, length=252)
            factors = np.where(hist["context_mask"][:, :3], hist["raw_factors"], np.nan)
            for j in range(n):
                allowed = hist["mask"][j, :, 0] & np.isfinite(factors).all(1)
                x = factors[allowed]
                if len(x) >= 202:
                    x = x - x.mean(0)
                    gram = x.T @ x
                    penalty = 0.05 * np.diag(np.diag(gram))
                    sigma = max(float(arrays["scale"][issue, j]), 0.001)
                    inv = np.linalg.pinv(gram + penalty)
                    arrays["beta_cov"][issue, j] = sigma**2 * inv @ gram @ inv
                else:
                    arrays["beta_cov"][issue, j] = np.eye(3) * 100
            if issue % 100 == 0:
                print(json.dumps({"data_issue": self.sessions[issue], "total": t}), flush=True)
        for origin in range(self.first + 1, t - 1):
            future = self.raw.raw_factors[origin + 1 : origin + 21]
            arrays["factors"][origin, : len(future)] = np.nan_to_num(future)
            for j in range(n):
                if not self.stocks.active[origin, j]:
                    continue
                # Endpoint labels can survive a missing intermediate quote. Entitlements may not.
                for k, horizon in enumerate(HORIZONS):
                    end = origin + horizon
                    if end >= t:
                        continue
                    try:
                        value = self.stocks.payoff(origin, end, j)
                    except ValueError:
                        continue
                    arrays["returns"][origin, j, k] = value
                    arrays["horizon_valid"][origin, j, k] = True
                    latest = int(panel.available_at[origin, j])
                    terminated = False
                    for day in range(origin + 1, end + 1):
                        action = panel.actions.get((day, j))
                        if terminated:
                            break
                        if action is not None:
                            latest = max(
                                latest,
                                int(
                                    panel.action_available_at.get((day, j), np.iinfo(np.int64).max)
                                ),
                            )
                            terminated = action.terminal_cash is not None
                        if day == end and not terminated:
                            latest = max(latest, int(panel.available_at[day, j]))
                    arrays["available_at"][origin, j, k] = latest
                for horizon in range(1, min(20, t - origin - 1) + 1):
                    try:
                        daily = self.stocks.path_returns(origin, origin + horizon, j)
                    except ValueError:
                        break
                    if np.isfinite(future[:horizon]).all():
                        arrays["daily"][origin, j, horizon - 1] = daily[-1]
                        arrays["daily_valid"][origin, j, horizon - 1] = True
        return arrays

    def _fit_stats(self):
        dates = np.asarray(self.sessions)
        fit = (dates >= self.protocol["formation"]) & (dates <= self.protocol["fit_through"])
        a = self.arrays
        center, scale = moments(
            a["stock"][fit, :, -2][:, self.fit_assets],
            a["stock_observed"][fit, :, -2][:, self.fit_assets],
            (0, 1),
        )
        mc, ms = moments(a["market"][fit, -2], a["market_observed"][fit, -2], (0,))
        fc, fs = moments(
            a["facts"][fit][:, self.fit_assets],
            a["facts_observed"][fit][:, self.fit_assets],
            (0, 1),
        )
        f = self.raw.raw_factors[fit].copy()
        admitted = (
            self.raw.context_available_at[fit, :3] <= self.raw.issue_times[np.flatnonzero(fit)[-1]]
        ) & np.isfinite(f)
        f[~admitted] = np.nan
        fcenter, fscale = np.nanmean(f, 0), np.maximum(np.nanstd(f, 0), 1e-5)
        r = self.raw.raw_returns[fit].copy()
        admitted_r = (
            self.raw.available_at[fit, :, 0] <= self.raw.issue_times[np.flatnonzero(fit)[-1]]
        )
        r[~admitted_r] = np.nan
        per_sigma = np.nanstd(r, axis=0)
        pooled = float(np.nanmedian(per_sigma[self.fit_assets]))
        per_sigma[~self.fit_assets] = pooled
        per_sigma = np.where(np.isfinite(per_sigma), np.maximum(per_sigma, 0.001), pooled)
        betas = a["beta"][fit][:, self.fit_assets]
        beta_scale = np.maximum(
            np.median(abs(betas - np.median(betas, axis=(0, 1))), axis=(0, 1)) * 1.4826,
            [0.1, 0.1, 0.1],
        )
        residual = r - np.einsum("tf,tnf->tn", np.nan_to_num(f - fcenter), a["beta"][fit])
        stats = {
            "stock_center": center,
            "stock_scale": scale,
            "market_center": mc,
            "market_scale": ms,
            "facts_center": fc,
            "facts_scale": fs,
            "factor_center": fcenter.tolist(),
            "factor_scale": fscale.tolist(),
            "return_unit": pooled,
            "beta_correction_scale": beta_scale.tolist(),
            "pooled_scale": pooled,
            "metric_scale": (per_sigma[:, None] * np.sqrt(HORIZONS)[None]).tolist(),
            "residual_correlation": correlation(residual, self.fit_assets),
            "return_correlation": correlation(r, self.fit_assets),
            "fit_through": self.protocol["fit_through"],
            "source_hash": self.version_hash,
            "fit_issuer_ids": self.contract["fit_issuers"],
            "facts_observed_fit_fraction": a["facts_observed"][fit][:, self.fit_assets]
            .mean(axis=(0, 1))
            .tolist(),
        }
        return stats

    def features(self, origin: int, lead: int = 0):
        issue = int(origin) - int(lead)
        if lead not in (0, 1) or issue < self.first or issue >= len(self.sessions):
            raise ValueError("Issue outside admitted formation/archive")
        names = (
            "stock",
            "stock_observed",
            "stock_age",
            "market",
            "market_observed",
            "market_age",
            "facts",
            "facts_observed",
            "facts_age",
            "beta",
            "scale",
            "beta_cov",
            "present",
            "counts",
        )
        result = {name: np.asarray(self.arrays[name][issue]).copy() for name in names}
        result["scale"] = np.where(
            result["scale"] > 1e-5, result["scale"], self.stats["pooled_scale"]
        ).astype(np.float32)
        # Past residuals use the exposure preceding each observed return.
        r = result["stock"][..., 1:, 0]
        beta = result["stock"][..., :-1, 4:7]
        f = result["market"][None, 1:, :3] - np.asarray(self.stats["factor_center"])
        valid = result["stock_observed"][..., 1:, 0] & result["stock_observed"][..., :-1, 4:7].all(
            -1
        )
        valid &= result["market_observed"][None, 1:, :3].all(-1)
        residual = r - np.sum(beta * f, -1)
        weights = np.exp2(-np.arange(r.shape[-1] - 1, -1, -1) / 20) * valid
        variance = (20 * self.stats["pooled_scale"] ** 2 + (weights * residual**2).sum(-1)) / (
            20 + weights.sum(-1)
        )
        result["scale"] = np.sqrt(np.maximum(variance, 1e-8)).astype(np.float32)
        result["lead"] = np.asarray(float(lead), np.float32)
        result["fit_assets"] = self.fit_assets.copy()
        result["issuer_group"] = np.asarray(
            [self.issuer_ids.index(i) for i in self.issuer_ids], dtype=np.int64
        )
        return result

    def batch(self, origins, lead=0):
        rows = [self.features(int(t), lead) for t in origins]
        return {name: np.stack([row[name] for row in rows]) for name in rows[0]}

    def targets(self, origin: int):
        return {
            name: np.asarray(self.arrays[name][origin]).copy()
            for name in (
                "daily",
                "daily_valid",
                "factors",
                "horizon_valid",
                "returns",
                "available_at",
            )
        }

    def labels(self, origins, training=True):
        result = {
            name: np.stack([self.targets(int(t))[name] for t in origins])
            for name in (
                "daily",
                "daily_valid",
                "factors",
                "horizon_valid",
                "returns",
                "available_at",
            )
        }
        present = self.arrays["present"][origins] & self.arrays["present"][np.asarray(origins) - 1]
        if training:
            present &= self.fit_assets
        result["daily_valid"] &= present[..., None]
        result["horizon_valid"] &= present[..., None]
        result["daily"] = np.where(result["daily_valid"], result["daily"], 0)
        result["returns"] = np.where(result["horizon_valid"], result["returns"], 0)
        return result

    def market_history(self, issue_index):
        return self.raw.recent_factor_history(int(issue_index), limit=10_000)
