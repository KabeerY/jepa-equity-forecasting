"""Fresh controlled worlds with unknown-onset, year-long monitoring."""

from __future__ import annotations

import numpy as np

from .core import ARMS, conditional_metrics, fit_window, issue_estimates

WORLDS = (
    "stable",
    "issuer_slope",
    "common_slope",
    "sector_slope",
    "market_volatility",
    "issuer_residual_scale",
    "weak_excitation",
    "missingness",
)
ISSUES = np.arange(312, 564, 5)
CAL_SEED, TEST_SEED = 141114100, 141114900


def panel(stats, seed, world):
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(350, 431))
    units = np.asarray(stats["factor_scale"])
    f = rng.normal(size=(625, 3)) * units
    logvol = np.zeros(625)
    for k in range(1, 625):
        logvol[k] = 0.9 * logvol[k - 1] + rng.normal(0, 0.08)
    beta = rng.normal(0, 0.4, (8, 3)) + [1, 0, 0]
    errors = rng.standard_t(7, (625, 8)) * np.sqrt(5 / 7)
    if world == "market_volatility":
        f[onset:, 0] *= 2
    if world == "weak_excitation":
        f[:, 2] *= 0.02
    if world == "issuer_residual_scale":
        errors[onset:, 0] *= 2
    r = f @ beta.T + 0.65 * stats["pooled_scale"] * np.exp(logvol[:, None]) * errors
    changed = {"issuer_slope": 1, "common_slope": 8, "sector_slope": 3}.get(world, 0)
    r[onset:, :changed] += 0.45 * f[onset:, :1]
    if world == "missingness":
        r[rng.random(r.shape) < np.linspace(0, 0.12, len(r))[:, None]] = np.nan
    relative = r[:, 0] - r[:, 1:].mean(1)
    return f, relative, onset


def monitor(f, r, units):
    values = np.full(len(ISSUES), np.nan)
    for k, issue in enumerate(ISSUES):
        old = fit_window(
            f[issue - 312 : issue - 60], r[issue - 312 : issue - 60], units
        )
        new = fit_window(f[issue - 60 : issue], r[issue - 60 : issue], units)
        if old is not None and new is not None:
            d = new.beta - old.beta
            covariance = old.covariance + new.covariance + np.eye(3) * 1e-12
            values[k] = d @ np.linalg.pinv(covariance) @ d
    persistence = np.full_like(values, np.nan)
    for k in range(4, len(values)):
        window = values[k - 4 : k + 1]
        if np.isfinite(window).all():
            persistence[k] = np.median(window)
    return values, persistence


def wilson(hits, n):
    if not n:
        return None
    z = 1.959963984540054
    p = hits / n
    den = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / den
    width = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(middle - width), float(middle + width)]


def episode_dates(values, cutoff):
    flags = np.isfinite(values) & (values > cutoff)
    episodes = []
    last = -10000
    previous = False
    for issue, flag in zip(ISSUES, flags, strict=True):
        if flag and not previous and issue - last >= 60:
            episodes.append(int(issue))
            last = issue
        previous = flag
    return episodes


def persistence_at_known_onset(f, r, onset, stats):
    issue = onset + 60
    unit = np.asarray(stats["factor_scale"])
    rolling = fit_window(f[issue - 252 : issue], r[issue - 252 : issue], unit)
    if rolling is None:
        return np.full((len(ARMS), 2, 4), np.nan)
    residual = r[issue - 252 : issue] - f[issue - 252 : issue] @ rolling.beta
    good = np.isfinite(residual)
    w = np.exp2(-np.arange(251, -1, -1) / 20) * good
    prior = 0.65 * stats["pooled_scale"] * np.sqrt(8 / 7)
    risk = np.sqrt((20 * prior**2 + np.nansum(w * residual**2)) / (20 + w.sum()))
    state = issue_estimates(
        r[issue - 312 : issue, None],
        f[issue - 312 : issue],
        np.array([risk]),
        unit,
        [True],
    )
    y = r[issue + 1 : issue + 61][None]
    values, valid = conditional_metrics(
        state["beta"],
        state["risk"],
        y,
        f[issue + 1 : issue + 61],
        np.isfinite(y) & state["issued_valid"][:, None],
        np.zeros(3),
    )
    return values[:, 0] if valid.all() else np.full((len(ARMS), 2, 4), np.nan)


def run(stats):
    from .run import RUN, save

    unit = np.asarray(stats["factor_scale"])
    cal = []
    for k in range(256):
        f, r, _ = panel(stats, CAL_SEED + k, "stable")
        _, persist = monitor(f, r, unit)
        cal.append(persist)
    cal = np.asarray(cal)
    assert np.isfinite(cal[:, 4:]).all()
    cutoff = float(np.quantile(np.nanmax(cal, axis=1), 0.95, method="higher"))
    save(
        "simulation_calibration.json",
        {
            "stable_worlds": 256,
            "seed": CAL_SEED,
            "annual_episode_threshold": cutoff,
            "frozen_before_test_worlds": True,
            "monitored_sessions": 252,
            "monitoring_step": 5,
        },
    )
    output = {
        "worlds": {},
        "threshold": cutoff,
        "calibration_seed": CAL_SEED,
        "test_seed": TEST_SEED,
        "onset_known_to_readout": False,
        "known_onset_persistence_is_separate_diagnostic": True,
    }
    for world in WORLDS:
        stats_by_world = []
        episodes = []
        delays = []
        eligible = []
        raw = []
        know = []
        onsets = []
        for k in range(256):
            f, r, onset = panel(stats, TEST_SEED + k, world)
            values, persist = monitor(f, r, unit)
            dates = episode_dates(persist, cutoff)
            after = [d - onset for d in dates if onset <= d <= onset + 90]
            stats_by_world.append(persist)
            episodes.append(len(dates))
            delays.append(min(after) if after else np.nan)
            eligible.append(np.isfinite(values).mean())
            raw.append(values)
            onsets.append(onset)
            know.append(persistence_at_known_onset(f, r, onset, stats))
        eligible = np.asarray(eligible)
        delays = np.asarray(delays)
        know = np.asarray(know)
        eligible_world = eligible >= 0.8
        # All-world denominators retain abstaining worlds. Conditional rates are separate.
        alerts = sum(n > 0 for n in episodes)
        detected = int(np.isfinite(delays).sum())
        supported = np.isfinite(know[:, 0, :, 0]).all(1)
        summary = {
            "worlds": 256,
            "annual_alert_worlds": alerts,
            "annual_alert_probability": alerts / 256,
            "annual_alert_wilson95": wilson(alerts, 256),
            "episodes_per_monitored_issuer_year": float(np.mean(episodes)),
            "monitoring_coverage": float(eligible.mean()),
            "worlds_with_80_percent_coverage": int(eligible_world.sum()),
            "detected_by_90_sessions": detected,
            "detection_rate_all_worlds": detected / 256,
            "median_detection_delay_sessions": float(np.nanmedian(delays))
            if detected
            else None,
            "pre_onset_alert_worlds": int(
                sum(
                    np.any(ISSUES[(np.isfinite(v) & (v > cutoff))] < onset)
                    for v, onset in zip(stats_by_world, onsets, strict=True)
                )
            ),
            "known_onset_supported_worlds": int(supported.sum()),
            "known_onset_scores": {
                name: np.nanmean(know[:, a], axis=0) for a, name in enumerate(ARMS)
            }
            if supported.any()
            else None,
        }
        output["worlds"][world] = summary
        np.savez_compressed(
            RUN / f"simulation_{world}.npz",
            statistic=np.asarray(raw),
            persistence=np.asarray(stats_by_world),
            known_onset_scores=know,
            onsets=onsets,
            issues=ISSUES,
            coverage=eligible,
        )
        print(
            {
                "simulation": world,
                "annual_alert": alerts / 256,
                "detected90": detected / 256,
                "coverage": float(eligible.mean()),
            },
            flush=True,
        )
    w = output["worlds"]
    output["monitoring_gate"] = bool(
        w["issuer_slope"]["detection_rate_all_worlds"] >= 0.7
        and w["issuer_slope"]["monitoring_coverage"] >= 0.8
        and all(
            w[name]["annual_alert_wilson95"][1] <= 0.1
            for name in ("stable", "market_volatility")
        )
    )
    output["financial_change_detector_qualified"] = False
    save("simulation_results.json", output)
