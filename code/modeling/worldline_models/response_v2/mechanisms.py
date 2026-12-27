"""Independent E2 episodes: constructed interventions, never market evidence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .cases import LabelBatch, packet_statistics
from .factors import FactorBlockLaw
from .features import UNAVAILABLE, PricePanel, compile_features
from .schema import digest
from .state import HistoryBatch
from .targets import fit_anchor_bank
from .transforms import FittedTransforms
from .windows import SessionClock

WORLDS = (
    "stable",
    "factor_variance",
    "beta_rotation",
    "noise_scale",
    "common_rotation",
    "outage",
    "joint",
    "weak_support",
    "curved_beta",
    "curved_mix",
)
TRAIN_WORLDS = (
    "stable",
    "factor_variance",
    "beta_rotation",
    "noise_scale",
    "common_rotation",
    "joint",
)
POST_ISSUES = (80, 96, 112, 123)
TRAIN_ISSUES = (83, 103)  # Both have a disjoint future 21-session packet inside 128.
QUERY = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])


@dataclass
class Episodes:
    factors: np.ndarray  # E,128,3, physical decimal units
    returns: np.ndarray  # E,128,32, physical decimal units; missing remains NaN
    before: np.ndarray  # E,32,3: private oracle coefficients, never a learner input
    after: np.ndarray
    world: tuple[str, ...]
    namespace: int

    @property
    def count(self):
        return len(self.factors)

    @property
    def content_hash(self):
        h = hashlib.sha256(digest({"namespace": self.namespace, "worlds": self.world}).encode())
        for a in (self.factors, self.returns, self.before, self.after):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def generate_episodes(count: int, *, namespace: int, world: str | None = None) -> Episodes:
    if world is not None and world not in WORLDS:
        raise ValueError("Unknown constructed intervention")
    rng = np.random.default_rng([61112091, namespace])
    covariance = np.full((3, 3), 0.25)
    np.fill_diagonal(covariance, 1)
    factors = rng.standard_normal((count, 128, 3)) @ np.linalg.cholesky(covariance).T
    before = rng.normal(0, 0.4, (count, 32, 3))
    after = before.copy()
    noise = rng.standard_t(7, (count, 128, 32)) * np.sqrt(5 / 7) * 0.5
    # Worlds use the same innovations and coefficients for a fixed namespace.
    worlds = (
        tuple(TRAIN_WORLDS[i % len(TRAIN_WORLDS)] for i in range(count))
        if world is None
        else (world,) * count
    )
    for e, name in enumerate(worlds):
        if name in ("factor_variance", "joint", "curved_mix"):
            factors[e, 64:, 0] *= 2
        if name == "weak_support":
            factors[e, :, 0] *= 0.05
        if name in ("beta_rotation", "joint", "weak_support", "curved_beta", "common_rotation"):
            ids = slice(None) if name == "common_rotation" else slice(0, 8)
            after[e, ids, 0] = -before[e, ids, 1]
            after[e, ids, 1] = before[e, ids, 0]
        if name in ("noise_scale", "joint"):
            noise[e, 64:] *= 2
    slopes = np.repeat(before[:, None], 128, axis=1)
    slopes[:, 64:] = after[:, None]
    responses = np.einsum("etnf,etf->etn", slopes, factors) + noise
    for e, name in enumerate(worlds):
        if name.startswith("curved"):
            responses[e, :, :4] += 0.4 * (factors[e, :, 0, None] ** 2 - 1)
        if name == "outage":
            responses[e, 64:, :8] = np.nan
    # The statistical model is in unit-scale simulation coordinates. Conversion
    # to 0.01 decimal returns lets the shared capital forecaster consume it.
    # No floor may silently alter the intended linear/noise intervention.
    if np.nanmin(responses) * 0.01 <= -1:
        raise ValueError(
            "Constructed statistical draw crosses the capital boundary; "
            "record/review rather than clip"
        )
    return Episodes(
        (factors * 0.01).astype(np.float32),
        (responses * 0.01).astype(np.float32),
        before.astype(np.float32),
        after.astype(np.float32),
        worlds,
        namespace,
    )


def identity_metadata():
    assets = tuple(f"FIXTURE_E2_ASSET_{n:03d}" for n in range(32))
    issuers = tuple(f"FIXTURE_E2_ISSUER_{n:03d}" for n in range(32))
    proxies = tuple("FIXTURE_E2_PROXY_" + v for v in ("SPY", "TLT", "HYG", "LQD"))
    fit = np.asarray([int(hashlib.sha256(v.encode()).hexdigest(), 16) % 5 != 0 for v in issuers])
    return assets, issuers, proxies, fit


class EpisodeFeatures:
    """The same price and feature builder, with independent episode boundaries."""

    def __init__(self, data: Episodes):
        self.data = data
        self.asset_ids, self.issuer_ids, self.proxy_ids, self.fit_assets = identity_metadata()
        self.clock = SessionClock()
        self.days = tuple(self.clock.span("2014-01-02", "2014-12-31")[:128])
        self.times = np.asarray(
            [pd.Timestamp(self.clock.close(day)).value + 30 * 60 * 10**9 for day in self.days]
        )
        self.get = lru_cache(maxsize=64)(self.get)

    def get(self, episode: int):
        raw = self.data.returns[episode]
        factors = self.data.factors[episode]
        returns = np.column_stack([raw, factors[:, 0], factors[:, 1], factors[:, 2], np.zeros(128)])
        observed = np.isfinite(returns)
        close = 100 * np.cumprod(1 + np.nan_to_num(returns), axis=0)
        previous = np.vstack([np.full((1, 36), 100.0), close[:-1]])
        opening = previous * (1 + 0.25 * np.nan_to_num(returns))
        prices = np.stack(
            [
                opening,
                np.maximum(opening, close) * 1.001,
                np.minimum(opening, close) * 0.999,
                close,
                np.full_like(close, 1e6),
            ],
            axis=-1,
        )
        prices[~observed] = np.nan
        availability = np.broadcast_to(self.times[:, None], (128, 36)).copy()
        availability[~observed] = UNAVAILABLE
        panel = PricePanel(
            self.days,
            (*self.asset_ids, *self.proxy_ids),
            (*self.issuer_ids, *("FIXTURE_E2_FUND",) * 4),
            prices,
            np.ones((128, 36)),
            availability,
            "synthetic_fixture",
        )
        return compile_features(panel, self.asset_ids, self.proxy_ids, self.fit_assets, self.clock)


def fit_episode_transforms(data: Episodes, *, progress=None) -> FittedTransforms:
    provider = EpisodeFeatures(data)
    sums = [np.zeros(12), np.zeros(12)]
    squares = [np.zeros(12), np.zeros(12)]
    counts = [np.zeros(12), np.zeros(12)]
    for e in range(data.count):
        f = provider.get(e)
        for j, values in enumerate((f.values[:, provider.fit_assets], f.context)):
            axes = tuple(range(values.ndim - 1))
            good = np.isfinite(values)
            sums[j] += np.where(good, values, 0).sum(axis=axes)
            squares[j] += np.where(good, values**2, 0).sum(axis=axes)
            counts[j] += good.sum(axis=axes)
        if progress and (e + 1) % 128 == 0:
            progress({"stage": "E2_fit_features", "episodes": e + 1, "total": data.count})
    means = [s / np.maximum(c, 1) for s, c in zip(sums, counts, strict=True)]
    scales = [
        np.sqrt(np.maximum(0, q / np.maximum(c, 1) - m**2))
        for q, c, m in zip(squares, counts, means, strict=True)
    ]
    scales = [np.where(v > 1e-12, v, 1) for v in scales]
    raw = data.returns[:, :, provider.fit_assets]
    unit = max(0.001, float(np.nanstd(raw)))
    quantiles = np.quantile(raw[np.isfinite(raw)] / unit, (np.arange(16) + 0.5) / 16)
    rng = np.random.default_rng([61112101, data.namespace])
    flattened = data.factors.reshape(-1, 3)
    sample = flattened[rng.choice(len(flattened), size=min(1024, len(flattened)), replace=False)]
    through = f"constructed_training_namespace_{data.namespace}"
    bank = fit_anchor_bank(sample, through, seed=61111)
    paths = np.stack([data.returns[:, t + 1 : t + 22] for t in TRAIN_ISSUES], axis=1)
    terminal = np.cumprod(1 + paths, axis=2) - 1
    scale = np.maximum(0.001, np.abs(terminal[:, :, [0, 4, 19]]).mean((0, 1)).T)
    pooled = scale[provider.fit_assets].mean(0)
    targets = {
        provider.asset_ids[n]: scale[n].tolist() for n in np.flatnonzero(provider.fit_assets)
    }
    origins = tuple(f"E2_TRAIN_{e:04d}:t{t}" for e in range(data.count) for t in TRAIN_ISSUES)
    return FittedTransforms(
        means[0],
        scales[0],
        means[1],
        scales[1],
        unit,
        targets,
        pooled,
        quantiles,
        bank,
        through,
        tuple(np.asarray(provider.issuer_ids)[provider.fit_assets]),
        origins,
    )


class EpisodeSessions:
    def __getitem__(self, index):
        return f"E2_TRAIN_{index // 128:04d}:t{index % 128}"


class EpisodeCases:
    """Adapter to the actual shared encoder, forecast and loss interfaces."""

    def __init__(self, data: Episodes, transforms: FittedTransforms):
        self.data, self.transforms = data, transforms
        self.provider = EpisodeFeatures(data)
        self.asset_ids, self.issuer_ids, self.proxy_ids, self.fit_assets = identity_metadata()
        self.features = SimpleNamespace(
            panel=SimpleNamespace(
                evidence="synthetic_fixture",
                security_ids=(*self.asset_ids, *self.proxy_ids),
                issuer_ids=(*self.issuer_ids, *("FIXTURE_E2_FUND",) * 4),
                sessions=EpisodeSessions(),
            )
        )
        self.formation = "independent_constructed_episodes"

    def present(self, index: int):
        e, t = divmod(int(index), 128)
        return self.provider.get(e).input_mask(t)

    def batch(self, origins, *, lead: int, training: bool):
        origins = np.asarray(origins, dtype=int)
        issues = origins - lead
        if np.any(origins // 128 != issues // 128):
            raise ValueError("Issue crosses an independent episode")
        names = np.flatnonzero(self.fit_assets) if training else np.arange(32)
        histories = [
            self.transforms.normalize(self.provider.get(int(i) // 128).history(int(i) % 128))
            for i in issues
        ]

        def stack(key, asset=False):
            return torch.from_numpy(
                np.stack([h[key][names] if asset else h[key] for h in histories])
            )

        present = torch.from_numpy(np.stack([self.present(i)[names] for i in issues]))
        batch = HistoryBatch(
            stack("values", True),
            stack("mask", True),
            stack("age", True),
            stack("context"),
            stack("context_mask"),
            stack("context_age"),
            present,
            torch.full((len(issues),), float(lead)),
            stack("past_responses", True),
            stack("factor_history"),
            torch.from_numpy(np.broadcast_to(self.fit_assets[names], present.shape).copy()),
        )
        return batch, issues, names

    def scenario_inputs(self, issues, names, correlation, *, count, seed):
        factors, noise = [], []
        chol = np.linalg.cholesky(correlation[np.ix_(names, names)])
        for index in issues:
            e, t = divmod(int(index), 128)
            x = self.provider.get(e).recent_factor_history(t)
            law = FactorBlockLaw(x, np.arange(len(x)), horizon=21)
            rng = np.random.default_rng([seed, int(index), 61112031])
            residual_rng = np.random.default_rng([seed, int(index), 61112031, 1])
            factors.append(law.sample(count, rng))
            residual = residual_rng.standard_normal((count, 21, len(names))) @ chol.T
            residual *= np.sqrt(5 / residual_rng.chisquare(7, (count, 21, 1)))
            noise.append(residual.transpose(0, 2, 1))
        return torch.tensor(np.asarray(factors), dtype=torch.float32), torch.tensor(
            np.asarray(noise), dtype=torch.float32
        )


class EpisodeOutcomes:
    def __init__(self, cases: EpisodeCases):
        self.cases = cases

    def packet(self, index: int):
        e, t = divmod(int(index), 128)
        if t + 21 >= 128:
            raise ValueError("No 21-session packet inside this independent episode")
        raw = self.cases.data.returns[e, t + 1 : t + 22].T.copy()
        factors = self.cases.data.factors[e, t + 1 : t + 22].copy()
        valid = np.isfinite(raw).all(1) & np.isfinite(factors).all()
        return (
            np.nan_to_num(raw),
            factors,
            valid,
            [None if v else "constructed_outage" for v in valid],
            np.full(32, t + 21, dtype=np.int64),
        )

    def batch(self, origins, names, *, through):
        packets = [self.packet(int(i)) for i in origins]
        daily = np.stack([v[0][names] for v in packets])
        factors = np.stack([v[1] for v in packets])
        valid = np.stack(
            [
                v[2][names] & self.cases.present(i)[names] & self.cases.present(i - 1)[names]
                for i, v in zip(origins, packets, strict=True)
            ]
        )
        stats = packet_statistics(daily, factors[:, None]) / self.cases.transforms.return_unit
        return LabelBatch(
            torch.tensor(daily, dtype=torch.float32),
            torch.tensor(factors, dtype=torch.float32),
            torch.from_numpy(valid),
            torch.tensor(
                self.cases.transforms.scales_for(tuple(self.cases.asset_ids[n] for n in names)),
                dtype=torch.float32,
            ),
            torch.tensor(stats, dtype=torch.float32),
        )


def episode_correlations(cases: EpisodeCases) -> dict:
    # Observable pooled regressions, never the generator's private coefficients.
    data = cases.data
    x = (data.factors.reshape(-1, 3) - cases.transforms.bank.center) / cases.transforms.bank.scale
    x = np.column_stack([np.ones(len(x)), x])
    y = data.returns.reshape(-1, 32) / cases.transforms.return_unit
    coefficients = np.zeros((32, 4))
    residual = y.copy()
    for n in np.flatnonzero(cases.fit_assets):
        coefficients[n] = np.linalg.solve(x.T @ x + np.diag([0, 4, 4, 4]), x.T @ y[:, n])
        residual[:, n] -= x @ coefficients[n]

    def corr(values):
        ids = np.flatnonzero(cases.fit_assets)
        centered = values[:, ids] - values[:, ids].mean(0)
        centered /= np.sqrt((centered**2).sum(0)).clip(1e-12)
        result = np.eye(32)
        result[np.ix_(ids, ids)] = 0.9 * (centered.T @ centered) + 0.1 * np.eye(len(ids))
        return result.tolist()

    return {
        "direct": corr(y),
        "residual": corr(residual),
        "fit_issuer_ids": list(cases.transforms.fit_issuer_ids),
        "through": cases.transforms.fit_through,
        "factor_coefficients_in_fixed_units": coefficients.tolist(),
        "shrinkage": 0.1,
    }


def exact_invariance(seed: int = 61112111) -> dict:
    rng = np.random.default_rng(seed)
    b = rng.normal(0, 0.4, (32, 3))
    covariance = np.full((3, 3), 0.25)
    np.fill_diagonal(covariance, 1)
    transform = np.diag([2, 1, 1])
    changed_covariance = transform @ covariance @ transform
    before = b @ QUERY.T
    after = b @ QUERY.T
    rotated = b.copy()
    rotated[:, 0], rotated[:, 1] = -b[:, 1], b[:, 0]
    return {
        "scope": "exact noiseless linear identity, not learned capability",
        "common_Q_slope_max_distance_under_factor_variance": float(np.max(np.abs(after - before))),
        "raw_cross_covariance_distance_under_factor_variance": float(
            np.linalg.norm(b @ (changed_covariance - covariance))
        ),
        "oracle_response_distance_under_rotation": float(np.linalg.norm((rotated - b) @ QUERY.T)),
        "numerical_tolerance": 1e-12,
    }


def analytic_distances(data: Episodes) -> dict:
    ecount = data.count
    output = {
        name: np.full((ecount, 32, len(POST_ISSUES)), np.nan)
        for name in ("rolling_beta", "raw_covariance", "oracle", "randomized_state")
    }
    support = np.zeros((ecount, 32, len(POST_ISSUES)), bool)
    before_f = data.factors[:, :64] / 0.01
    before_r = data.returns[:, :64] / 0.01
    for e in range(ecount):
        for k, t in enumerate(POST_ISSUES):
            after_f = data.factors[e, t - 59 : t + 1] / 0.01
            after_r = data.returns[e, t - 59 : t + 1] / 0.01
            for n in range(32):
                pre_ok = np.isfinite(before_r[e, :, n]) & np.isfinite(before_f[e]).all(1)
                post_ok = np.isfinite(after_r[:, n]) & np.isfinite(after_f).all(1)
                x0, x1 = before_f[e, pre_ok], after_f[post_ok]
                if len(x0) < 50 or len(x1) < 50:
                    continue
                # The seven fixed common-Q questions must lie in the observed
                # coordinate ranges in both windows. Weak excitation abstains.
                ranges = all(
                    np.all(QUERY >= x.min(0)) and np.all(QUERY <= x.max(0)) for x in (x0, x1)
                )
                if not ranges:
                    continue
                design0, design1 = (
                    np.column_stack([np.ones(len(x0)), x0]),
                    np.column_stack([np.ones(len(x1)), x1]),
                )
                if max(np.linalg.cond(design0), np.linalg.cond(design1)) > 1e5:
                    continue
                beta0 = np.linalg.lstsq(design0, before_r[e, pre_ok, n], rcond=None)[0][1:]
                beta1 = np.linalg.lstsq(design1, after_r[post_ok, n], rcond=None)[0][1:]
                cov0 = np.mean(
                    (x0 - x0.mean(0))
                    * (before_r[e, pre_ok, n] - before_r[e, pre_ok, n].mean())[:, None],
                    axis=0,
                )
                cov1 = np.mean(
                    (x1 - x1.mean(0)) * (after_r[post_ok, n] - after_r[post_ok, n].mean())[:, None],
                    axis=0,
                )
                support[e, n, k] = True
                output["rolling_beta"][e, n, k] = np.sqrt(np.mean((QUERY @ (beta1 - beta0)) ** 2))
                output["raw_covariance"][e, n, k] = np.linalg.norm(cov1 - cov0)
                output["oracle"][e, n, k] = np.sqrt(
                    np.mean((QUERY @ (data.after[e, n] - data.before[e, n])) ** 2)
                )
                random = np.random.default_rng([61112121, data.namespace, e, n, k]).standard_normal(
                    3
                )
                output["randomized_state"][e, n, k] = np.sqrt(np.mean((QUERY @ random) ** 2))
    return {"distances": output, "supported": support}


@torch.no_grad()
def learned_distances(
    model, cases: EpisodeCases, *, progress=None
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    distances = np.full((cases.data.count, 32, len(POST_ISSUES)), np.nan)
    slope_distances = distances.copy()
    for e in range(cases.data.count):
        indexes = np.asarray([e * 128 + 63, *[e * 128 + t for t in POST_ISSUES]])
        history, _, _ = cases.batch(indexes, lead=0, training=False)
        state = model.encode(history)
        # Hold market/context and peer pool fixed at the preceding state for each
        # query. A changed state can still fail this common-question diagnostic.
        z = state.z
        c = state.context[:1].expand(len(indexes), -1)
        pool = state.pool[:1].expand(len(indexes), -1)
        combined = torch.cat(
            [
                z,
                c[:, None].expand(-1, 32, -1),
                pool[:, None].expand(-1, 32, -1),
                torch.zeros((len(indexes), 32, 1)),
            ],
            -1,
        )
        output = model.core.head(combined)
        slope = output[..., 1:4] / model.factor_scale[None, None] * model.return_unit
        slope_delta = slope[1:] - slope[:1]
        slope_distances[e] = torch.sqrt(
            torch.einsum("tnf,qf->tnq", slope_delta, torch.tensor(QUERY, dtype=torch.float32))
            .square()
            .mean(-1)
        ).T.numpy()
        k = len(model.core.anchors)
        predictor_input = torch.cat(
            [
                z[:, :, None].expand(-1, -1, k, -1),
                c[:, None, None].expand(-1, 32, k, -1),
                model.core.anchors[None, None].expand(len(indexes), 32, -1, -1),
                torch.zeros((len(indexes), 32, k, 1)),
            ],
            -1,
        )
        packet = model.core.predictor(predictor_input)
        distances[e] = (packet[1:] - packet[:1]).square().mean((-1, -2)).sqrt().T.numpy()
        if progress and (e + 1) % 64 == 0:
            progress(
                {
                    "stage": "E2_learned_queries",
                    "arm": model.arm,
                    "episodes": e + 1,
                    "total": cases.data.count,
                }
            )
    return distances, slope_distances


def calibrated_detection(
    null_distance: np.ndarray,
    test_distance: np.ndarray,
    support: np.ndarray,
    *,
    world: str,
    namespace: int,
) -> dict:
    # Calibrate the maximum over the four checks, so 5% is an episode budget.
    finite_null = np.where(np.isfinite(null_distance), null_distance, -np.inf).max(-1)
    allowed = np.isfinite(finite_null) & (finite_null > -np.inf)
    values = finite_null[allowed]
    if not len(values):
        return {"status": "unsupported_null_calibration"}
    threshold = float(np.quantile(values, 0.95, method="higher"))
    greater = float((values > threshold).mean())
    equal = float((values == threshold).mean())
    tie_probability = np.clip((0.05 - greater) / max(equal, 1e-12), 0, 1)
    rng = np.random.default_rng([61112131, namespace])
    tie = rng.random(test_distance.shape[:2]) < tie_probability
    flags = support & (
        (test_distance > threshold) | ((test_distance == threshold) & tie[..., None])
    )
    changed = np.zeros(test_distance.shape[:2], bool)
    if world in ("beta_rotation", "weak_support", "joint", "curved_beta"):
        changed[:, :8] = True
    elif world == "common_rotation":
        changed[:] = True
    supported_any = support.any(-1)
    alerted = flags.any(-1)

    def rate(mask):
        use = mask & supported_any
        return float(alerted[use].mean()) if use.any() else None

    delay = np.full(changed.shape, np.nan)
    for k, t in enumerate(POST_ISSUES):
        newly = flags[..., k] & ~np.isfinite(delay)
        delay[newly] = t - 64
    true_alerts = changed & alerted
    return {
        "status": "constructed_detection_only",
        "threshold": threshold,
        "tie_probability": float(tie_probability),
        "null_calibration_episode_issuer_count": len(values),
        "candidate_issuer_episodes": int(changed.size),
        "supported_issuer_episodes": int(supported_any.sum()),
        "unsupported_issuer_episodes": int((~supported_any).sum()),
        "planted_beta_issuer_episodes": int(changed.sum()),
        "supported_planted_beta_episodes": int((changed & supported_any).sum()),
        "planted_beta_detection_rate": rate(changed),
        "no_beta_change_alert_rate": rate(~changed),
        "median_first_detection_delay": float(np.nanmedian(delay[true_alerts]))
        if true_alerts.any()
        else None,
        "factor_or_noise_change_is_not_a_beta_change_label": True,
    }
