"""Unknown-onset environment/omitted-driver challenges for physical reference readouts."""

from __future__ import annotations

import numpy as np

from .common import RUN, save

ISSUES = np.arange(312, 564, 5)
WORLDS = (
    "stable",
    "issuer_equity_change",
    "hidden_sector_change",
    "sector_change",
    "common_change",
    "market_volatility",
    "residual_scale",
    "correlation_shift",
    "nonlinear_environment_shift",
    "nonlinear_company_change",
    "mixed_correlation_and_company",
    "weak_excitation",
    "missingness",
)
READOUTS = ("market_only", "market_and_sector", "environment_conditional")


def panel(seed, world):
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(350, 431))
    length = 625
    market = rng.normal(size=length)
    independent = rng.normal(size=length)
    context = rng.normal(0, 0.5, length)
    rho = np.zeros(length)
    if world in ("correlation_shift", "mixed_correlation_and_company"):
        rho[onset:] = 0.6
    sector = rho * market + np.sqrt(1 - rho * rho) * independent
    if world == "market_volatility":
        market[onset:] *= 2
    if world == "nonlinear_environment_shift":
        context[onset:] += 1
    if world == "weak_excitation":
        sector *= 0.02
    beta = rng.normal(1, 0.4, 8)
    gamma = rng.normal(0, 0.4, 8)
    gamma[0] += 1
    nonlinear = rng.normal(0, 0.1, 8)
    nonlinear[0] += 0.6
    logvol = np.zeros(length)
    for t in range(1, length):
        logvol[t] = 0.9 * logvol[t - 1] + rng.normal(0, 0.08)
    errors = rng.standard_t(7, (length, 8)) * np.sqrt(5 / 7)
    if world == "residual_scale":
        errors[onset:, 0] *= 2
    returns = (
        market[:, None] * beta
        + sector[:, None] * gamma
        + (context * market)[:, None] * nonlinear
    )
    returns += 0.9 * np.exp(logvol[:, None]) * errors
    if world == "issuer_equity_change":
        returns[onset:, 0] += 0.45 * market[onset:]
    if world in ("hidden_sector_change", "mixed_correlation_and_company"):
        returns[onset:, 0] += 0.45 * sector[onset:]
    if world == "sector_change":
        returns[onset:, :3] += 0.45 * sector[onset:, None]
    if world == "common_change":
        returns[onset:] += 0.45 * market[onset:, None]
    if world == "nonlinear_company_change":
        returns[onset:, 0] += 0.5 * context[onset:] * market[onset:]
    if world == "missingness":
        returns[rng.random(returns.shape) < np.linspace(0, 0.12, length)[:, None]] = (
            np.nan
        )
    y = returns[:, 0] - returns[:, 1:].mean(1)
    return np.c_[market, sector, market * context], y, onset


def fit(x, y):
    good = np.isfinite(x).all(1) & np.isfinite(y)
    if good.sum() < 0.8 * len(y):
        return None
    xx = np.where(good[:, None], x, 0)
    yy = np.where(good, y, 0)
    xc = np.where(good[:, None], x - xx.sum(0) / good.sum(), 0)
    yc = np.where(good, y - yy.sum() / good.sum(), 0)
    gram = xc.T @ xc
    diag = np.diag(gram)
    if (diag / good.sum()).min() < 0.01:
        return None
    corr = gram / np.sqrt(np.outer(diag, diag))
    if np.linalg.eigvalsh(corr)[0] < 0.02:
        return None
    bread = np.linalg.inv(gram + 0.05 * np.diag(diag))
    coef = bread @ (xc.T @ yc)
    error = yc - xc @ coef
    scores = xc * error[:, None]
    meat = scores.T @ scores
    for lag in range(1, 6):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / 6) * (cross + cross.T)
    covariance = bread @ meat @ bread * good.sum() / max(1, good.sum() - x.shape[1] - 1)
    return coef, covariance


def monitor(x, y, columns):
    values = np.full(len(ISSUES), np.nan)
    for i, issue in enumerate(ISSUES):
        old = fit(x[issue - 312 : issue - 60, :columns], y[issue - 312 : issue - 60])
        new = fit(x[issue - 60 : issue, :columns], y[issue - 60 : issue])
        if old is not None and new is not None:
            d = new[0] - old[0]
            values[i] = (
                d @ np.linalg.pinv(old[1] + new[1] + np.eye(columns) * 1e-10) @ d
            )
    persistence = np.full_like(values, np.nan)
    for i in range(4, len(values)):
        if np.isfinite(values[i - 4 : i + 1]).all():
            persistence[i] = np.median(values[i - 4 : i + 1])
    return values, persistence


def wilson(hits, n):
    p = hits / n
    z = 1.959963984540054
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    d = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - d), float(c + d)]


def run():
    calibration = {}
    cutoffs = {}
    for name, columns in zip(READOUTS, (1, 2, 3), strict=True):
        cal = []
        for k in range(256):
            x, y, _ = panel(141146000 + k, "stable")
            _, p = monitor(x, y, columns)
            cal.append(p)
        calibration[name] = np.asarray(cal)
        cutoffs[name] = float(
            np.quantile(np.nanmax(cal, axis=1), 0.95, method="higher")
        )
    save(
        "environment_falsifier_calibration.json",
        {
            "worlds": 256,
            "seed": 141146000,
            "cutoffs": cutoffs,
            "fixed_before_evaluation_worlds": True,
            "criterion": "95th percentile of annual maximum three-of-five statistic",
        },
    )
    results = {}
    for world in WORLDS:
        result = {}
        saved = {}
        for name, columns in zip(READOUTS, (1, 2, 3), strict=True):
            values = []
            onsets = []
            cover = []
            detected = []
            delays = []
            for k in range(256):
                x, y, onset = panel(141147000 + k, world)
                raw, p = monitor(x, y, columns)
                values.append(p)
                onsets.append(onset)
                cover.append(np.isfinite(raw).mean())
                alerts = ISSUES[np.isfinite(p) & (p > cutoffs[name])]
                delays.append(
                    float(
                        (
                            alerts[(alerts >= onset) & (alerts <= onset + 90)] - onset
                        ).min()
                    )
                    if np.any((alerts >= onset) & (alerts <= onset + 90))
                    else np.nan
                )
                detected.append(bool(np.isfinite(delays[-1])))
            values = np.asarray(values)
            any_alert = np.any(np.isfinite(values) & (values > cutoffs[name]), axis=1)
            hits = int(any_alert.sum())
            n_detected = int(sum(detected))
            result[name] = {
                "annual_alert_worlds": hits,
                "annual_alert_probability": hits / 256,
                "annual_alert_wilson95": wilson(hits, 256),
                "coverage": float(np.mean(cover)),
                "detected_within_90_sessions": n_detected,
                "detection_fraction_all_worlds": n_detected / 256,
                "median_delay_if_detected": float(np.nanmedian(delays))
                if n_detected
                else None,
                "true_company_relative_function_change": world
                in (
                    "issuer_equity_change",
                    "hidden_sector_change",
                    "sector_change",
                    "nonlinear_company_change",
                    "mixed_correlation_and_company",
                ),
            }
            saved[name] = values
        np.savez_compressed(
            RUN / f"environment_{world}.npz", **saved, issues=ISSUES, onsets=onsets
        )
        results[world] = result
        print(
            {
                "environment_world": world,
                "annual_alerts": {
                    k: round(v["annual_alert_probability"], 3)
                    for k, v in result.items()
                },
            },
            flush=True,
        )
    save(
        "environment_falsifiers.json",
        {
            "worlds_per_mechanism": 256,
            "calibration_worlds": 256,
            "results": results,
            "readouts": {
                "market_only": "restricted projection",
                "market_and_sector": "both observed drivers",
                "environment_conditional": "observed drivers plus declared environment interaction",
            },
            "onset_unknown_to_readout": True,
            "fixed_peer_legs": 7,
            "heavy_tails": "Student7",
            "noise_volatility": "AR1 log volatility",
            "trading_or_financial_detector_qualified": False,
            "trained_neural_detector_tested": False,
            "interpretation": "Measurement falsifiers with known simulated truth; additional observed drivers can separate some environment and company mechanisms. No financial economic identity claim.",
        },
    )


if __name__ == "__main__":
    run()
