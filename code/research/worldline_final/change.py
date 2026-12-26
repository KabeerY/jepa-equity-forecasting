"""Finite physical-response falsifiers; no new neural training or identity claim."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from information_expansion.panel import physical_view
from worldline_models.company_features_v3 import _loadings
from worldline_models.company_response_v3_1.detector import episodes, wilson

from .common import RUN, read, save, utc
from .data import Source, ewma, rolling
from .metrics import chunks

NULL_WORLDS = (
    "stable",
    "market_volatility",
    "common_slope",
    "weak_excitation",
    "missingness",
    "observed_correlation",
    "omitted_correlation",
    "nonlinear_environment",
)
CHANGE_WORLDS = ("issuer_slope", "sector_slope", "issuer_residual_scale")
UNITS = np.array([0.01, 0.006, 0.005])


def simulate(seed, world, days=910, names=8):
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(610, 651))
    z = rng.normal(size=(days, 4))
    f = z[:, :3] * UNITS
    beta = rng.normal(scale=0.25, size=(names, 3)) + [1, 0, 0]
    coefficients = np.broadcast_to(beta, (days, names, 3)).copy()
    hidden = z[:, 3] * 0.006
    hidden_loading = rng.normal(scale=0.4, size=names)
    volatility = np.zeros(days)
    for t in range(1, days):
        volatility[t] = 0.9 * volatility[t - 1] + rng.normal(scale=0.08)
    noise = (
        0.012
        * np.exp(volatility[:, None])
        * rng.standard_t(7, size=(days, names))
        * np.sqrt(5 / 7)
    )
    if world == "market_volatility":
        f[onset:, 0] *= 2
    elif world == "common_slope":
        coefficients[onset:, :, 0] += 0.45
    elif world == "issuer_slope":
        coefficients[onset:, 0, 0] += 0.45
    elif world == "sector_slope":
        coefficients[onset:, :3, 0] += 0.45
    elif world == "issuer_residual_scale":
        noise[onset:, 0] *= 2
    elif world == "weak_excitation":
        f[:, 2] *= 0.02
    elif world == "observed_correlation":
        f[onset:, 1] = (
            0.9 * (UNITS[1] / UNITS[0]) * f[onset:, 0]
            + np.sqrt(1 - 0.9**2) * f[onset:, 1]
        )
    elif world == "omitted_correlation":
        hidden[onset:] = (
            0.85 * (0.006 / UNITS[0]) * f[onset:, 0]
            + np.sqrt(1 - 0.85**2) * hidden[onset:]
        )
    elif world == "nonlinear_environment":
        f[onset:, 0] *= 1.7
    elif world not in ("stable", "missingness"):
        raise ValueError(world)
    r = (
        np.einsum("tf,tnf->tn", f, coefficients)
        + noise
        + hidden[:, None] * hidden_loading
    )
    if world == "nonlinear_environment":
        # The fixed nonlinear response is unchanged as excitation shifts.
        r += (
            0.0025
            * ((f[:, 0] / UNITS[0]) ** 2 - 1)[:, None]
            * np.linspace(0.5, 1.5, names)
        )
    observed = (
        rng.uniform(size=r.shape) >= (0.12 * np.arange(days) / days)[:, None]
        if world == "missingness"
        else np.ones_like(r, bool)
    )
    return {
        "returns": r,
        "observed": observed,
        "factors": f,
        "onset": onset,
        "volume": 1e6 * np.exp(rng.normal(scale=0.15, size=r.shape) + np.abs(r) / 0.04),
        "seed": seed,
        "world": world,
        "true_coefficients": coefficients,
    }


def inputs(simulation):
    r, f = simulation["returns"], simulation["factors"]
    days, names = r.shape
    part = [np.arange(days)]
    close = 100 * np.exp(np.cumsum(r, axis=0))
    opening = np.r_[np.full((1, names), 100.0), close[:-1]] * np.exp(0.3 * r)
    price = {
        "close": np.where(simulation["observed"], close, np.nan),
        "open": np.where(simulation["observed"], opening, np.nan),
        "high": np.maximum(opening, close) * 1.005,
        "low": np.minimum(opening, close) * 0.995,
        "volume": simulation["volume"],
        "splits": np.ones_like(close),
    }
    simple_f = np.expm1(f)
    stock, market, capital, count, volume = physical_view(
        price, simple_f, part, np.ones(names, bool)
    )
    stock = np.concatenate((stock, np.full((days, names, 1), 0.5, np.float32)), axis=-1)
    context = np.concatenate((market, np.full((days, 34), np.nan, np.float32)), axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_r = np.log1p(capital)
    load, observations = _loadings(log_r, f)
    total, factor_rms = ewma(log_r, part), ewma(f, part, initial=0.01)
    prior = np.stack(
        (
            np.log(np.maximum(total, 0.0001)),
            np.log(np.maximum(load[..., 3], 0.0001)),
            load[..., 0],
            load[..., 1],
            load[..., 2],
            *[
                np.broadcast_to(
                    np.log(np.maximum(factor_rms[:, j], 0.0001))[:, None], r.shape
                )
                for j in range(3)
            ],
            stock[..., 8],
            np.log(np.maximum(rolling(log_r, 20, part, minimum=16), 0.0001)),
            np.log(np.maximum(rolling(log_r, 60, part, minimum=48), 0.0001)),
            stock[..., 3],
            observations / 252,
        ),
        axis=-1,
    ).astype(np.float32)
    source = object.__new__(Source)
    source.days = (
        pd.bdate_range("2014-01-02", periods=days).to_numpy().astype("datetime64[D]")
    )
    source.segment = np.zeros(days, int)
    source.normal = read(RUN / "normalization.json")
    source.arrays = {
        "stock": stock,
        "context": context,
        "facts": np.full((days, names, 12), np.nan, np.float32),
        "facts_publication_age": np.full((days, names, 12), 9999, np.uint16),
        "facts_period_age": np.full((days, names, 12), 9999, np.uint16),
        "filing_memory": np.full((days, names, 4), -1, np.int16),
        "loading_counts": count,
    }
    source.cache = {
        name: source.normalize(source.arrays[name], name)
        for name in ("stock", "context", "facts")
    }
    normalized_prior = source.normalize(prior, "prior")
    return SimpleNamespace(
        source=source,
        prior=prior,
        normalized_prior=normalized_prior,
        factor_rms=factor_rms,
        sigma=total,
        returns=log_r,
        factors=f,
        count=observations,
        load=load,
    )


@torch.no_grad()
def neural_profiles(model, synthetic, view, device="mps", times=None):
    days, names = synthetic.returns.shape
    times = np.arange(503, min(days, 845)) if times is None else np.asarray(times)
    issues = np.repeat(times, names)
    assets = np.tile(np.arange(names), len(times))
    beta = np.empty((len(issues), 3), np.float32)
    residual = np.empty(len(issues), np.float32)
    surprise = np.empty(len(issues), np.float32)
    normal = read(RUN / "target_normalization.json")
    for rows in chunks(np.arange(len(issues)), 256):
        t, a = issues[rows], assets[rows]
        h = {
            k: torch.as_tensor(v, device=device)
            for k, v in synthetic.source.history(t, a, view, 252).items()
        }
        raw = synthetic.prior[t, a]
        batch = {
            "history": h,
            "prior": torch.tensor(synthetic.normalized_prior[t, a], device=device),
            "prior_mask": torch.tensor(np.isfinite(raw), device=device),
            "sigma_daily": torch.tensor(
                synthetic.sigma[t, a].astype(np.float32), device=device
            ),
            "beta": torch.tensor(np.nan_to_num(raw[:, 2:5], nan=0), device=device),
            "factor_rms": torch.tensor(
                synthetic.factor_rms[t].astype(np.float32), device=device
            ),
        }
        z, anchor, revision, code, decoded = model.codes(batch)
        correction = model.conditional(decoded)[:, 2, 1:4].cpu().numpy()
        b = (
            np.nan_to_num(raw[:, 2:5], nan=0)
            + synthetic.sigma[t, a, None] / synthetic.factor_rms[t] * correction
        )
        risk = model.risk_activity(decoded[:, 2])[:, 0].cpu().numpy()
        predicted_total = synthetic.sigma[t, a] * np.exp(
            np.clip(normal["risk"]["center"] + normal["risk"]["scale"] * risk, -5, 5)
        )
        variance = predicted_total**2 - np.sum(
            (b * synthetic.factor_rms[t]) ** 2, axis=-1
        )
        beta[rows] = b
        residual[rows] = np.where(
            variance > 0, np.sqrt(np.maximum(variance, 0)), np.nan
        )
        # Surprise is a separate matured one-session innovation, not an alert label.
        out = model(batch)
        loc = (out["weights"][:, 0] * out["location"][:, 0]).sum(-1).cpu().numpy()
        future_t = np.minimum(t + 1, days - 1)
        observed = synthetic.returns[future_t, a]
        surprise[rows] = np.where(
            t + 1 < days, (observed - loc) / np.maximum(predicted_total, 1e-4), np.nan
        )
    return {
        "times": times,
        "beta": beta.reshape(len(times), names, 3),
        "residual": residual.reshape(len(times), names),
        "surprise": surprise.reshape(len(times), names),
        "residual_is_implied_decomposition": True,
    }


def statistical_profiles(synthetic, method, times=None):
    times = (
        np.arange(503, min(len(synthetic.returns), 845))
        if times is None
        else np.asarray(times)
    )
    if method == "rolling":
        b, residual = synthetic.load[..., :3], synthetic.load[..., 3]
    else:
        names = synthetic.returns.shape[1]
        b = np.zeros((*synthetic.returns.shape, 3))
        residual = np.full_like(synthetic.returns, 0.012)
        xx, xy, yy, weight = (
            np.zeros((names, 3, 3)),
            np.zeros((names, 3)),
            np.zeros(names),
            np.zeros(names),
        )
        for t, (x, raw) in enumerate(
            zip(synthetic.factors, synthetic.returns, strict=True)
        ):
            valid = np.isfinite(raw)
            y = np.where(valid, raw, 0)
            xx, xy, yy, weight = (
                0.97 * xx + valid[:, None, None] * np.outer(x, x),
                0.97 * xy + y[:, None] * x,
                0.97 * yy + y * y,
                0.97 * weight + valid,
            )
            system = xx + 0.05 * np.maximum(np.diagonal(xx, axis1=1, axis2=2), 1e-8)[
                :, :, None
            ] * np.eye(3)
            b[t] = np.linalg.solve(system, xy[..., None])[..., 0]
            residual[t] = np.sqrt(
                np.maximum(
                    (
                        yy
                        - 2 * (b[t] * xy).sum(-1)
                        + np.einsum("bi,bij,bj->b", b[t], xx, b[t])
                    )
                    / np.maximum(weight, 1),
                    1e-8,
                )
            )
        if method == "shrunk":
            b = 0.5 * b + 0.5 * synthetic.load[..., :3]
    return {"times": times, "beta": b[times], "residual": residual[times]}


def excitation(synthetic, t):
    f = synthetic.factors[max(0, t - 125) : t + 1] / UNITS
    covariance = np.cov(f, rowvar=False)
    return bool(
        len(f) >= 126
        and np.linalg.eigvalsh(covariance).min() >= 0.1
        and synthetic.count[t, 0] >= 202
    )


def statistics(profile, synthetic, lag=90):
    times = np.asarray(profile["times"])
    lookup = {int(t): i for i, t in enumerate(times)}
    values, allowed, dates = [], [], []
    for j, t in enumerate(times):
        if int(t - lag) not in lookup:
            continue
        i = lookup[int(t - lag)]
        delta = profile["beta"][j] - profile["beta"][i]
        specific = delta[0] - np.median(delta[1:], axis=0)
        before, after = profile["residual"][i], profile["residual"][j]
        residual_valid = (
            np.isfinite(before).all()
            and np.isfinite(after).all()
            and (before > 0).all()
            and (after > 0).all()
        )
        residual_change = (
            np.log(after / before) if residual_valid else np.full(len(before), np.nan)
        )
        reference_noise = float(synthetic.load[t - lag, 0, 3])
        mean = float(np.linalg.norm(specific * UNITS) / max(reference_noise, 1e-4))
        risk = (
            float(abs(residual_change[0] - np.median(residual_change[1:])))
            if residual_valid
            else np.nan
        )
        values.append([mean, risk])
        allowed.append(
            [
                excitation(synthetic, t)
                and excitation(synthetic, t - lag)
                and np.isfinite(reference_noise),
                excitation(synthetic, t)
                and excitation(synthetic, t - lag)
                and residual_valid,
            ]
        )
        dates.append(int(t))
    return {
        "times": np.asarray(dates),
        "score": np.asarray(values),
        "allowed": np.asarray(allowed),
    }


def bayesian_statistics(synthetic):
    """Past-only marginal likelihood ratio over three unknown candidate cuts."""
    rows, times = [], np.arange(593, min(len(synthetic.returns), 845))

    def evidence(x, y, sigma):
        residual = y - x @ np.array([1.0, 0, 0])
        matrix = np.eye(3) + x.T @ x / sigma**2
        rhs = x.T @ residual / sigma**2
        return (
            -0.5 * len(y) * np.log(2 * np.pi * sigma**2)
            - 0.5 * (residual @ residual) / sigma**2
            + 0.5 * rhs @ np.linalg.solve(matrix, rhs)
            - 0.5 * np.linalg.slogdet(matrix)[1]
        )

    for t in times:
        x = synthetic.factors[t - 89 : t + 1]
        y = synthetic.returns[t - 89 : t + 1, 0]
        valid = np.isfinite(y) & np.isfinite(x).all(1)
        x, y = x[valid], y[valid]
        sigma = max(float(synthetic.load[t - 90, 0, 3]), 1e-4)
        if len(y) < 72 or not np.isfinite(sigma):
            rows.append([0.0, 0.0])
            continue
        base = evidence(x, y, sigma)
        gain = max(
            evidence(x[:cut], y[:cut], sigma) + evidence(x[cut:], y[cut:], sigma) - base
            for cut in (24, 36, 48)
            if cut < len(y) - 20
        )
        # Separate scale evidence; this is not called a beta-change posterior.
        midpoint = len(y) // 2
        error = y - x @ synthetic.load[t - 90, 0, :3]
        scale = (
            abs(
                np.log(
                    max(np.mean(error[midpoint:] ** 2), 1e-8)
                    / max(np.mean(error[:midpoint] ** 2), 1e-8)
                )
            )
            / 2
        )
        rows.append([max(gain, 0), scale])
    allowed = np.asarray(
        [
            [excitation(synthetic, t) and excitation(synthetic, t - 90)] * 2
            for t in times
        ]
    )
    return {"times": times, "score": np.asarray(rows), "allowed": allowed}


def alerts(measure, threshold, channel=None):
    scores, allowed = measure["score"], measure["allowed"]
    channels = (scores > threshold[None]) & allowed & np.isfinite(scores)
    # Separate supported channels; a missing residual decomposition cannot
    # silently erase a valid mean-response observation.
    indices = sorted(
        set(
            i
            for j in (range(2) if channel is None else [channel])
            for i in episodes(channels[:, j], allowed[:, j])
        )
    )
    return np.asarray([measure["times"][i] for i in indices], int)


def run(models, calibration_repetitions=64, test_repetitions=128):
    folder = RUN / "M6"
    folder.mkdir(parents=True, exist_ok=True)
    methods = ["rolling", "discounted", "shrunk", "bayesian_change_point"] + list(
        models
    )

    def measured(seed, world):
        synthetic = inputs(simulate(seed, world))
        result = {
            name: statistics(statistical_profiles(synthetic, name), synthetic)
            for name in ("rolling", "discounted", "shrunk")
        }
        result["bayesian_change_point"] = bayesian_statistics(synthetic)
        for name, item in models.items():
            profile = neural_profiles(
                item["model"], synthetic, item["view"], item["device"]
            )
            result[name] = statistics(profile, synthetic)
        return result

    maxima = {name: [] for name in methods}
    calibration_path = folder / "thresholds.json"
    if calibration_path.exists():
        thresholds = {
            name: np.asarray(value)
            for name, value in read(calibration_path)["thresholds"].items()
        }
    else:
        for world_index, world in enumerate(NULL_WORLDS):
            for repetition in range(calibration_repetitions):
                seed = 162000 + 1000 * world_index + repetition
                path = folder / "calibration" / f"{world}_{repetition}.json"
                if path.exists():
                    values = read(path)
                else:
                    result = measured(seed, world)
                    values = {
                        name: [
                            float(
                                np.max(
                                    m["score"][
                                        m["allowed"][:, j]
                                        & np.isfinite(m["score"][:, j]),
                                        j,
                                    ]
                                )
                            )
                            if (
                                m["allowed"][:, j] & np.isfinite(m["score"][:, j])
                            ).any()
                            else 0.0
                            for j in range(2)
                        ]
                        for name, m in result.items()
                    }
                    save(path, values)
                for name in methods:
                    maxima[name].append(values[name])
        thresholds = {
            name: np.maximum(np.quantile(values, 0.975, axis=0), [0.01, 0.01])
            for name, values in maxima.items()
        }
        save(
            calibration_path,
            {
                "at": utc(),
                "thresholds": thresholds,
                "null_worlds": NULL_WORLDS,
                "repetitions_per_world": calibration_repetitions,
                "calibration_seed_base": 162000,
                "rule": "97.5th percentile of supported yearly maximum per channel; then fixed 3-of-5 episodes",
                "test_outcomes_used": False,
            },
        )
    summary = {name: {} for name in methods}
    for world_index, world in enumerate(NULL_WORLDS + CHANGE_WORLDS):
        outcomes = {name: [] for name in methods}
        for repetition in range(test_repetitions):
            seed = 182000 + 1000 * world_index + repetition
            path = folder / "test" / f"{world}_{repetition}.json"
            if path.exists():
                record = read(path)
            else:
                simulation = simulate(seed, world)
                measures = measured(seed, world)
                onset = simulation["onset"]
                record = {}
                for name, m in measures.items():
                    emitted = alerts(m, thresholds[name])
                    expected_channel = 1 if world == "issuer_residual_scale" else 0
                    expected_alerts = alerts(m, thresholds[name], expected_channel)
                    in_window = expected_alerts[
                        (expected_alerts >= onset) & (expected_alerts <= onset + 90)
                    ]
                    record[name] = {
                        "annual_any_alert": bool(len(emitted)),
                        "detected_within_90": bool(len(in_window)),
                        "delay": int(in_window[0] - onset) if len(in_window) else None,
                        "mean_support_fraction": float(m["allowed"][:, 0].mean()),
                        "risk_support_fraction": float(m["allowed"][:, 1].mean()),
                        "onset_supplied_to_detector": False,
                    }
                save(path, record)
            for name in methods:
                outcomes[name].append(record[name])
        for name, records in outcomes.items():
            count = sum(r["annual_any_alert"] for r in records)
            detected = sum(r["detected_within_90"] for r in records)
            delays = [r["delay"] for r in records if r["delay"] is not None]
            summary[name][world] = {
                "trials": len(records),
                "any_alert_rate": count / len(records),
                "annual_false_alert_CI95": wilson(count, len(records))
                if world in NULL_WORLDS
                else None,
                "detected_within_90_rate": detected / len(records),
                "detection_CI95": wilson(detected, len(records)),
                "median_delay": float(np.median(delays)) if delays else None,
                "mean_support_fraction": float(
                    np.mean([r["mean_support_fraction"] for r in records])
                ),
                "risk_support_fraction": float(
                    np.mean([r["risk_support_fraction"] for r in records])
                ),
            }
        save(
            folder / "progress.json",
            {"at": utc(), "completed_world": world, "summary": summary},
        )
        print({"M6_world_completed": world, "trials": test_repetitions}, flush=True)
    qualification = {}
    for name, worlds in summary.items():
        false_ok = all(
            worlds[w]["annual_false_alert_CI95"][1] <= 0.1 for w in NULL_WORLDS
        )
        power_ok = all(
            worlds[w]["detected_within_90_rate"] >= 0.7 for w in CHANGE_WORLDS
        )
        support_ok = (
            all(
                worlds[w]["mean_support_fraction"] >= 0.8
                for w in ("issuer_slope", "sector_slope")
            )
            and worlds["issuer_residual_scale"]["risk_support_fraction"] >= 0.8
        )
        support_ok = (
            support_ok
            and all(
                worlds[w]["mean_support_fraction"] >= 0.8
                for w in (
                    "stable",
                    "market_volatility",
                    "common_slope",
                    "observed_correlation",
                    "omitted_correlation",
                    "nonlinear_environment",
                )
            )
            and worlds["stable"]["risk_support_fraction"] >= 0.8
        )
        qualification[name] = {
            "false_alert_gate": false_ok,
            "power_gate": power_ok,
            "support_gate": support_ok,
            "synthetic_screen_pass": false_ok and power_ok and support_ok,
            "economic_identity_qualified": False,
        }
    result = {
        "at": utc(),
        "summary": summary,
        "qualification": qualification,
        "status": "exploratory; independent economic corroboration is separate",
        "old_worlds_retained": True,
        "new_worlds_added": [
            "observed_correlation",
            "omitted_correlation",
            "nonlinear_environment",
        ],
        "fully_warmed_compare": True,
        "comparison_lag": 90,
        "unknown_onset_range": [610, 650],
        "neural_stress_scope": "synthetic missing-filing/extra-ETF inputs; not financial confirmation",
        "residual_risk_warning": "neural future-total risk is decomposed using issue-known factor variance; negative implied residual variance abstains",
        "new_neural_parents": 0,
    }
    save(folder / "results.json", result)
    return result
