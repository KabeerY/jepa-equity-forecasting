"""Paired issue panels with a strict separation between history and outcomes."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from .factors import FactorBlockLaw
from .features import UNAVAILABLE, FeaturePanel
from .schema import digest
from .state import HistoryBatch
from .transforms import FittedTransforms
from .windows import SessionClock, capital_path

HORIZONS = (1, 5, 20)


def packet_statistics(daily: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Return, realized variation, maximum drawdown and relative return at 5/21."""
    cumulative = np.cumprod(1 + daily, axis=-1)
    result = []
    for h in (5, 21):
        wealth = cumulative[..., :h]
        peak = np.maximum.accumulate(
            np.concatenate([np.ones((*wealth.shape[:-1], 1)), wealth], axis=-1), axis=-1
        )[..., 1:]
        drawdown = np.divide(wealth, peak, out=np.zeros_like(wealth), where=peak > 0) - 1
        market = np.prod(1 + factors[..., :h, 0], axis=-1) - 1
        result.extend(
            [
                wealth[..., -1] - 1,
                np.sqrt(np.mean(daily[..., :h] ** 2, axis=-1)),
                drawdown.min(axis=-1),
                wealth[..., -1] - 1 - market,
            ]
        )
    return np.stack(result, axis=-1)


@dataclass
class LabelBatch:
    daily: torch.Tensor  # B,N,21: same start(v), irrespective of issue lead
    factors: torch.Tensor  # B,21,3 physical decimal units
    valid: torch.Tensor  # B,N: common 21-session support
    scales: torch.Tensor  # N,3 fit-only terminal-payoff units
    statistics: torch.Tensor  # B,N,8, normalized response units


class CaseBook:
    """Only this input object is required at inference. It owns no outcome cache."""

    def __init__(
        self,
        features: FeaturePanel,
        transforms: FittedTransforms,
        fit_assets: np.ndarray,
        *,
        formation: str,
        clock: SessionClock | None = None,
    ):
        self.features, self.transforms = features, transforms
        self.fit_assets = np.asarray(fit_assets, dtype=bool).copy()
        if self.fit_assets.shape != (len(features.asset_indices),):
            raise ValueError("Fit issuer permission shape differs")
        expected = set(transforms.fit_issuer_ids)
        actual = {
            features.panel.issuer_ids[int(features.asset_indices[n])]
            for n in np.flatnonzero(self.fit_assets)
        }
        if actual != expected:
            raise ValueError("Fitted transforms belong to different issuers")
        self.formation = formation
        self.clock = clock or SessionClock()
        self.asset_ids = tuple(features.panel.security_ids[n] for n in features.asset_indices)
        self.issuer_ids = tuple(features.panel.issuer_ids[n] for n in features.asset_indices)
        self._prior_rows: list[np.ndarray] = []
        self._prior_matrix = np.eye(49) * 4
        self._prior_matrix[0, 0] = 1e-8
        self._prior_rhs = np.zeros((49, 8))
        self._prior_coefficients = np.zeros((49, 8))
        self._prior_count = 0
        self._prior_pending = []
        self._prior_support_rows: list[np.ndarray] = []
        self._prior_fit_hashes: list[str] = []
        # Caches belong to this dataset instance, rather than retaining old panels
        # through a class-level decorated method after a queue advances.
        self.history = lru_cache(maxsize=128)(self.history)
        self.present = lru_cache(maxsize=8192)(self.present)
        self.factor_law = lru_cache(maxsize=128)(self.factor_law)

    def history(self, issue: int) -> dict:
        return self.transforms.normalize(self.features.history(issue))

    def present(self, issue: int) -> np.ndarray:
        return self.features.input_mask(issue)

    def factor_law(self, issue: int) -> FactorBlockLaw:
        x = self.features.recent_factor_history(issue)
        return FactorBlockLaw(x, np.arange(len(x)), horizon=21)

    def snapshot_hash(self, issue: int) -> str:
        """Future rows and global source-file hashes cannot change an admitted snapshot."""
        h = self.history(issue)
        return digest(
            {
                "issue": self.features.panel.sessions[issue],
                "transforms": self.transforms.content_hash,
                "security_ids": self.asset_ids,
                "history": {name: np.asarray(value).tolist() for name, value in h.items()},
                "present": self.present(issue).tolist(),
                "factor_history": self.features.recent_factor_history(issue).tolist(),
            }
        )

    def prior(self, issue: int) -> np.ndarray:
        """Pooled expanding OOF ridge prior, then frozen at the model fit boundary.

        Targets enter only after their 21-session end and actual source arrival.
        Each prior prediction uses the same current 126-session feature interface.
        Held-out issuers contribute no fit rows. Evaluation never updates the prior
        weights, so this arm cannot acquire an extra long-history information set.
        """
        f, p = self.features, self.features.panel
        for t in range(len(self._prior_rows), issue + 1):
            if t == 0 or f.segment[t] != f.segment[t - 1]:
                self._prior_pending.clear()
            start = t - 21
            if (
                start >= 0
                and f.segment[start] == f.segment[t]
                and p.sessions[start] >= self.formation
                and p.sessions[t] <= self.transforms.fit_through
            ):
                factors = f.raw_factors[start + 1 : t + 1]
                factor_ok = np.isfinite(factors).all()
                if factor_ok:
                    inputs = self._prior_vector(start)
                    paired = (
                        self.present(start) & self.present(start - 1)
                        if start > 0
                        else np.zeros_like(self.fit_assets)
                    )
                    for n in np.flatnonzero(self.fit_assets):
                        if not paired[n]:
                            continue
                        panel_n = int(f.asset_indices[n])
                        available = max(
                            p.outcome_available_at(start, 21, panel_n, self.clock),
                            int(f.context_available_at[start + 1 : t + 1, :3].max()),
                        )
                        if available == UNAVAILABLE:
                            continue
                        reference = p.prices[start, panel_n, 3]
                        try:
                            wealth = capital_path(
                                reference, [p.step(i, panel_n) for i in range(start + 1, t + 1)]
                            )
                        except ValueError:
                            continue
                        previous = np.r_[reference, wealth[:-1]]
                        daily = np.divide(
                            wealth - previous,
                            previous,
                            out=np.zeros_like(wealth),
                            where=previous > 0,
                        )
                        heapq.heappush(
                            self._prior_pending,
                            (
                                available,
                                start,
                                int(n),
                                inputs[n],
                                packet_statistics(daily, factors) / self.transforms.return_unit,
                            ),
                        )
            updated = False
            while (
                self._prior_pending
                and self._prior_pending[0][0] <= f.issue_times[t]
                and p.sessions[t] <= self.transforms.fit_through
            ):
                _, _, _, x, statistics = heapq.heappop(self._prior_pending)
                weight = 1 / self.fit_assets.sum()
                self._prior_matrix += weight * np.outer(x, x)
                self._prior_rhs += weight * np.outer(x, statistics)
                self._prior_count += 1
                updated = True
            if updated:
                self._prior_coefficients = np.linalg.solve(self._prior_matrix, self._prior_rhs)
            prediction = self._prior_vector(t) @ self._prior_coefficients
            self._prior_rows.append(prediction.astype(np.float32))
            self._prior_support_rows.append(
                np.full(len(self.asset_ids), self._prior_count > 0, dtype=bool)
            )
            self._prior_fit_hashes.append(digest(self._prior_coefficients.tolist()))
        return self._prior_rows[issue].copy()

    def _prior_vector(self, issue: int) -> np.ndarray:
        h = self.history(issue)
        n = len(self.asset_ids)
        return np.column_stack(
            [
                np.ones(n),
                h["values"][:, -1],
                np.broadcast_to(h["context"][-1], (n, 12)),
                h["mask"][:, -1],
                np.broadcast_to(h["context_mask"][-1], (n, 12)),
            ]
        )

    def prior_fit_hash(self, issue: int) -> str:
        self.prior(issue)
        return self._prior_fit_hashes[issue]

    def prior_manifest(self) -> dict:
        eligible = [
            t
            for t, day in enumerate(self.features.panel.sessions)
            if day <= self.transforms.fit_through
        ]
        if not eligible:
            raise ValueError("No prior fitting prefix")
        last = eligible[-1]
        self.prior(last)
        return {
            "kind": "expanding_OOF_pooled_ridge_then_frozen",
            "ridge_penalty": 4,
            "fit_through": self.transforms.fit_through,
            "fit_issuer_ids": list(self.transforms.fit_issuer_ids),
            "input": "intercept, 12 asset+12 context current features and corresponding masks; "
            "same lawful 126-session history",
            "targets": "return, RMS daily return, max drawdown and market-relative return at 5/21, "
            "frozen response units",
            "coefficients": self._prior_coefficients.tolist(),
            "coefficient_hash": self._prior_fit_hashes[last],
            "matured_fit_rows": self._prior_count,
            "updates_after_fit_boundary": False,
        }

    def prior_support(self, issue: int) -> np.ndarray:
        self.prior(issue)
        return self._prior_support_rows[issue].copy()

    def frozen_prior(self, issue: int, manifest: dict) -> np.ndarray:
        """Apply checkpointed fit weights without reconstructing any training labels."""
        if self.features.panel.sessions[issue] <= self.transforms.fit_through:
            raise ValueError("Frozen prior is for post-fit inference, not OOF training targets")
        coefficients = np.asarray(manifest.get("coefficients"), dtype=float)
        if (
            manifest.get("kind") != "expanding_OOF_pooled_ridge_then_frozen"
            or manifest.get("ridge_penalty") != 4
            or manifest.get("fit_through") != self.transforms.fit_through
            or manifest.get("fit_issuer_ids") != list(self.transforms.fit_issuer_ids)
            or manifest.get("updates_after_fit_boundary") is not False
            or coefficients.shape != (49, 8)
            or not np.isfinite(coefficients).all()
            or digest(coefficients.tolist()) != manifest.get("coefficient_hash")
            or not isinstance(manifest.get("matured_fit_rows"), int)
            or manifest["matured_fit_rows"] <= 0
        ):
            raise ValueError("Frozen prior does not match the fitted model contract")
        return (self._prior_vector(issue) @ coefficients).astype(np.float32)

    def batch(
        self, origins: np.ndarray | list[int], *, lead: int, training: bool
    ) -> tuple[HistoryBatch, np.ndarray, np.ndarray]:
        if lead not in (0, 1):
            raise ValueError("Unsupported issue lead")
        origins = np.asarray(origins, dtype=int)
        issues = origins - lead
        if np.any(issues < 0):
            raise ValueError("No lawful preceding issue session")
        f = self.features
        if np.any(f.segment[issues] != f.segment[origins]):
            raise ValueError("Paired issues cross a reserved/calendar gap")
        names = np.flatnonzero(self.fit_assets) if training else np.arange(len(self.asset_ids))
        histories = [self.history(int(t)) for t in issues]

        def stack(name: str, asset: bool = False) -> torch.Tensor:
            values = [h[name][names] if asset else h[name] for h in histories]
            return torch.from_numpy(np.stack(values))

        present = torch.from_numpy(np.stack([self.present(int(t))[names] for t in issues]))
        batch = HistoryBatch(
            stack("values", True),
            stack("mask", True),
            stack("age", True),
            stack("context"),
            stack("context_mask"),
            stack("context_age"),
            present,
            torch.full((len(origins),), float(lead)),
            stack("past_responses", True),
            stack("factor_history"),
            torch.from_numpy(np.broadcast_to(self.fit_assets[names], present.shape).copy()),
        )
        return batch, issues, names

    def scenario_inputs(
        self,
        issues: np.ndarray,
        names: np.ndarray,
        correlation: np.ndarray,
        *,
        count: int,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        factors, residual = [], []
        chol = np.linalg.cholesky(correlation[np.ix_(names, names)])
        for issue in issues:
            # Separate streams keep scenario IDs paired across direct/scenario/auxiliary arms.
            key = [seed, int(issue), 61112031]
            frng = np.random.default_rng(key)
            rrng = np.random.default_rng([*key, 1])
            factors.append(self.factor_law(int(issue)).sample(count, frng))
            normal = rrng.standard_normal((count, 21, len(names))) @ chol.T
            noise = normal * np.sqrt(5 / rrng.chisquare(7, (count, 21, 1)))
            residual.append(noise.transpose(0, 2, 1))
        return (
            torch.from_numpy(np.asarray(factors, dtype=np.float32)),
            torch.from_numpy(np.asarray(residual, dtype=np.float32)),
        )


class OutcomeBook:
    """Matured packets; deliberately separate from the inference API."""

    def __init__(self, cases: CaseBook):
        self.cases = cases
        self.packet = lru_cache(maxsize=8192)(self.packet)

    def packet(
        self, origin: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str | None], np.ndarray]:
        c, f = self.cases, self.cases.features
        p, n = f.panel, len(c.asset_ids)
        daily = np.zeros((n, 21), dtype=np.float64)
        valid, availability = np.zeros(n, dtype=bool), np.full(n, UNAVAILABLE, dtype=np.int64)
        reasons: list[str | None] = [None] * n
        factors = f.raw_factors[origin + 1 : origin + 22]
        if len(factors) != 21 or not np.isfinite(factors).all():
            return (
                daily,
                np.zeros((21, 3), np.float32),
                valid,
                ["missing_future_factors"] * n,
                availability,
            )
        factor_time = int(f.context_available_at[origin + 1 : origin + 22, :3].max())
        for j, panel_n in enumerate(f.asset_indices):
            outcome, reason = p.realization(origin, 21, int(panel_n), c.clock)
            reasons[j] = reason
            if outcome is not None:
                daily[j] = outcome[1]
                valid[j] = True
                availability[j] = max(
                    factor_time, p.outcome_available_at(origin, 21, int(panel_n), c.clock)
                )
        return daily, factors.copy(), valid, reasons, availability

    def origins(
        self, start: str, end: str, *, fit_only: bool = False, evaluation: bool = False
    ) -> tuple[np.ndarray, dict]:
        c, f = self.cases, self.cases.features
        boundary = c.clock.calendar.date_to_session(pd.Timestamp(end), direction="previous")
        cutoff = pd.Timestamp(c.clock.issue(boundary.strftime("%Y-%m-%d"))).value
        indexes, report = (
            [],
            {
                "candidate_dates": 0,
                "eligible_dates": 0,
                "unsupported_asset_dates": 0,
                "purged_issue_boundary_dates": 0,
            },
        )
        for t, day in enumerate(f.panel.sessions):
            if day < max(start, c.formation) or day > end or t < 1:
                continue
            report["candidate_dates"] += 1
            if evaluation and f.panel.sessions[t - 1] <= c.transforms.fit_through:
                report["purged_issue_boundary_dates"] += 1
                continue
            if f.segment[t - 1] != f.segment[t] or c.clock.shift(day, 21) > end:
                continue
            _, _, valid, _, availability = self.packet(t)
            allowed = c.present(t) & c.present(t - 1) & valid & (availability <= cutoff)
            if fit_only:
                allowed &= c.fit_assets
            report["unsupported_asset_dates"] += int(
                ((~allowed) & (c.fit_assets if fit_only else np.ones_like(allowed))).sum()
            )
            if allowed.any():
                indexes.append(t)
        report["eligible_dates"] = len(indexes)
        return np.asarray(indexes, dtype=int), report

    def batch(self, origins: np.ndarray, names: np.ndarray, *, through: str) -> LabelBatch:
        packets = [self.packet(int(t)) for t in origins]
        end = self.cases.clock.calendar.date_to_session(pd.Timestamp(through), direction="previous")
        cutoff = pd.Timestamp(self.cases.clock.issue(end.strftime("%Y-%m-%d"))).value
        daily = np.stack([p[0][names] for p in packets])
        factors = np.stack([p[1] for p in packets])
        valid = np.stack(
            [
                p[2][names]
                & (p[4][names] <= cutoff)
                & (self.cases.clock.shift(self.cases.features.panel.sessions[t], 21) <= through)
                & self.cases.present(int(t))[names]
                & self.cases.present(int(t - 1))[names]
                for t, p in zip(origins, packets, strict=True)
            ]
        )
        stats = packet_statistics(daily, factors[:, None]) / self.cases.transforms.return_unit
        scales = self.cases.transforms.scales_for(tuple(self.cases.asset_ids[n] for n in names))
        return LabelBatch(
            torch.tensor(daily, dtype=torch.float32),
            torch.tensor(factors, dtype=torch.float32),
            torch.from_numpy(valid),
            torch.tensor(scales, dtype=torch.float32),
            torch.tensor(stats, dtype=torch.float32),
        )
