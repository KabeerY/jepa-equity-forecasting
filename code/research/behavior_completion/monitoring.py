"""Unknown-onset challenges applied to actual frozen issue-only company readouts."""

from __future__ import annotations

import numpy as np
import torch

from information_expansion.dataset import View
from information_expansion.falsifiers import ISSUES as BASE_ISSUES
from information_expansion.falsifiers import WORLDS, wilson
from information_expansion.model import tensor_history
from information_expansion.panel import physical_view

from .common import RUN, read, save, setup, sha, utc
from .data import source_view
from .model import MatchedModel
from .probability import issue_total_rms
from .train import load_checkpoint

MECHANISMS = (*WORLDS, "omitted_driver_correlation_shift")
ISSUES = BASE_ISSUES + 126
TIMES = np.unique(np.r_[ISSUES, ISSUES - 60])


def warmed_panel(seed, world):
    """Same declared mechanisms with 126 additional genuine stable-history days."""
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(350, 431)) + 126
    length = 625 + 126
    market = rng.normal(size=length)
    independent = rng.normal(size=length)
    environment = rng.normal(0, 0.5, length)
    rho = np.zeros(length)
    if world in ("correlation_shift", "mixed_correlation_and_company"):
        rho[onset:] = 0.6
    sector = rho * market + np.sqrt(1 - rho * rho) * independent
    if world == "market_volatility":
        market[onset:] *= 2
    if world == "nonlinear_environment_shift":
        environment[onset:] += 1
    if world == "weak_excitation":
        sector *= 0.02
    beta = rng.normal(1, 0.4, 8)
    gamma = rng.normal(0, 0.4, 8)
    gamma[0] += 1
    nonlinear = rng.normal(0, 0.1, 8)
    nonlinear[0] += 0.6
    logvol = np.zeros(length)
    for i in range(1, length):
        logvol[i] = 0.9 * logvol[i - 1] + rng.normal(0, 0.08)
    errors = rng.standard_t(7, (length, 8)) * np.sqrt(5 / 7)
    if world == "residual_scale":
        errors[onset:, 0] *= 2
    returns = (
        market[:, None] * beta
        + sector[:, None] * gamma
        + (environment * market)[:, None] * nonlinear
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
        returns[onset:, 0] += 0.5 * environment[onset:] * market[onset:]
    if world == "missingness":
        returns[rng.random(returns.shape) < np.linspace(0, 0.12, length)[:, None]] = (
            np.nan
        )
    return (
        np.c_[market, sector, market * environment],
        returns[:, 0] - returns[:, 1:].mean(1),
        onset,
    )


def synthetic_view(seed, world, normalization):
    original = "stable" if world == "omitted_driver_correlation_shift" else world
    x, y, onset = warmed_panel(seed, original)
    full_y = warmed_panel(seed, "stable")[1] if world == "missingness" else y.copy()
    if world == "omitted_driver_correlation_shift":
        rng = np.random.default_rng(seed + 500000)
        independent = rng.normal(size=len(y))
        rho = np.zeros(len(y))
        rho[onset:] = 0.6
        hidden = rho * x[:, 0] + np.sqrt(1 - rho * rho) * independent
        y = y + 0.6 * hidden
        full_y = y
    f = x * np.asarray(normalization["context"]["scale"][:3])
    unit = normalization["stock"]["scale"][0]
    # A market-like baseline makes the focal relative-response fixture resemble
    # an absolute company return; common peer changes still cancel by design.
    returns = unit * (x[:, 0] + y)
    full_returns = unit * (x[:, 0] + full_y)
    assert (full_returns > -1).all()
    close = 100 * np.cumprod(1 + full_returns)
    previous = np.r_[100, close[:-1]]
    op = previous * (1 + 0.3 * full_returns)
    high = np.maximum(op, close) * 1.003
    low = np.minimum(op, close) / 1.003
    rng = np.random.default_rng(seed + 800000)
    volume = 1e6 * np.exp(rng.normal(0, 0.2, len(y)) + 0.15 * abs(full_returns / unit))
    observed = np.isfinite(returns)
    prices = {
        k: np.where(observed, v, np.nan)[:, None]
        for k, v in (
            ("close", close),
            ("open", op),
            ("high", high),
            ("low", low),
            ("volume", volume),
        )
    }
    prices["splits"] = np.ones((len(y), 1))
    stock, context, _, counts, vol = physical_view(
        prices,
        f,
        [np.arange(len(y))],
        np.array([True]),
        capital_returns=returns[:, None],
    )
    environment = np.divide(
        x[:, 2], x[:, 0], out=np.zeros(len(y)), where=abs(x[:, 0]) > 1e-8
    )
    context = np.c_[
        context, np.log(20) + 0.2 * environment, 0.01 + 0.02 * environment
    ].astype(np.float32)
    view = View.__new__(View)
    view.ciks = np.array(["synthetic-focal"])
    view.segment = np.zeros(len(y), int)
    view.normalization = normalization
    view.arrays = {
        "stock": stock,
        "context": context,
        "loading_counts": counts,
        "close": prices["close"],
        "comparable_volume": vol,
        "facts": np.full((len(y), 1, 8), np.nan, np.float32),
        "facts_publication_age": np.full((len(y), 1, 8), 9999, np.uint16),
        "facts_period_age": np.full((len(y), 1, 8), 9999, np.uint16),
    }
    return view, onset


def rolling_estimate(view, issue, start, length):
    r = np.asarray(view.arrays["stock"][start : start + length, 0, 0], float)
    factors = np.asarray(view.arrays["context"][start : start + length, :3], float)
    unit = np.asarray(view.normalization["context"]["scale"][:3])
    good = np.isfinite(r) & np.isfinite(factors).all(1)
    if good.sum() < 0.8 * length:
        return None
    x = factors[good] / unit
    y = r[good]
    x = x - x.mean(0)
    y = y - y.mean()
    gram = x.T @ x
    diag = np.diag(gram)
    if (diag / len(x)).min() < 0.01:
        return None
    corr = gram / np.sqrt(np.outer(diag, diag))
    if np.linalg.eigvalsh(corr)[0] < 0.02:
        return None
    return np.linalg.solve(gram + 0.05 * np.diag(diag), x.T @ y) / unit


def collect_worlds(seed_base, world, n, models, heads, mode, normalization):
    all_histories = []
    betas = []
    rolling = []
    risk = []
    onsets = []
    support = []
    risk_support = []
    for k in range(n):
        view, onset = synthetic_view(seed_base + k, world, normalization)
        onsets.append(onset)
        by_time = {}
        beta_time = {}
        rms_time = {}
        valid_time = {}
        for issue in TIMES:
            issue = int(issue)
            by_time[issue] = view.history(issue, mode, [0])
            beta_time[issue] = np.asarray(view.arrays["stock"][issue - 1, 0, 4:7])
            rms_time[issue] = float(issue_total_rms(view, issue, np.array([0]))[0])
            valid_time[issue] = (
                np.isfinite(view.arrays["stock"][issue - 126 : issue, 0, 0]).sum()
                >= 101
            )
        all_histories.append(
            {
                key: np.concatenate(
                    [
                        by_time[int(t)][key]
                        if key not in ("context", "context_mask", "context_age")
                        else by_time[int(t)][key][None]
                        for t in TIMES
                    ],
                    axis=0,
                )
                for key in next(iter(by_time.values()))
            }
        )
        betas.append(np.stack([beta_time[int(t)] for t in TIMES]))
        local_rolling = []
        local_risk = []
        local_support = []
        local_risk_support = []
        for issue in ISSUES:
            issue = int(issue)
            recent = rolling_estimate(view, issue, issue - 60, 60)
            old = rolling_estimate(view, issue, issue - 312, 252)
            valid = (
                valid_time[issue]
                and valid_time[issue - 60]
                and recent is not None
                and old is not None
            )
            local_rolling.append(recent - old if valid else np.full(3, np.nan))
            local_support.append(valid)
            rv = valid_time[issue] and valid_time[issue - 60]
            local_risk_support.append(rv)
            local_risk.append(
                [np.log(rms_time[issue] / rms_time[issue - 60])] if rv else [np.nan]
            )
        rolling.append(local_rolling)
        risk.append(local_risk)
        support.append(local_support)
        risk_support.append(local_risk_support)
    history = {
        key: np.concatenate([h[key] for h in all_histories], axis=0)
        for key in all_histories[0]
    }
    beta = np.concatenate(betas, axis=0)
    result = {"ROLLING": np.asarray(rolling), "RISK_ONLY": np.asarray(risk)}
    support = np.asarray(support)
    time_index = {int(t): i for i, t in enumerate(TIMES)}
    now = np.array([time_index[int(t)] for t in ISSUES])
    before = np.array([time_index[int(t - 60)] for t in ISSUES])
    for label, model in models.items():
        states = []
        predictions = []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(beta), 128):
                h = tensor_history(
                    {key: value[start : start + 128] for key, value in history.items()}
                )
                pred = model.serve(h)
                states.append(pred["state"].numpy())
                predictions.append(pred["observable"].numpy())
        state = np.concatenate(states)
        pred = np.concatenate(predictions)
        norm = read(RUN / "normalization.json")
        output = pred * np.asarray(norm["target_scale"]) + norm["target_center"]
        repaired = apply_repair(state, beta, heads[label])
        for head, values in (
            ("ORIGINAL", output[:, 5:]),
            ("REPAIRED", repaired[:, 5:]),
        ):
            values = values.reshape(n, len(TIMES), 3)
            delta = values[:, now] - values[:, before]
            result[label + "_" + head] = np.where(support[..., None], delta, np.nan)
    return result, np.asarray(onsets)


def apply_repair(state, beta, head):
    x = np.c_[
        np.ones(len(state)),
        ((state - head["input_mean"]) / head["input_scale"]).clip(-10, 10),
    ]
    output = np.full((len(state), 8), np.nan)
    for k, name in enumerate(
        (
            "return1",
            "return5",
            "return20",
            "log_risk20",
            "log_relative_volume20",
            "beta_equity20",
            "beta_duration20",
            "beta_credit20",
        )
    ):
        output[:, k] = (x @ np.asarray(head["coefficients"][name])) * head[
            "target_scale"
        ][k] + head["target_mean"][k]
        if k >= 5:
            output[:, k] += np.nan_to_num(beta[:, k - 5])
    return output


def statistic(values, mean, precision):
    centered = values - mean
    score = np.einsum("...f,fg,...g->...", centered, precision, centered)
    persistent = np.full_like(score, np.nan)
    for i in range(4, score.shape[1]):
        packet = score[:, i - 4 : i + 1]
        complete = np.isfinite(packet).all(1)
        persistent[complete, i] = np.median(packet[complete], axis=1)
    return persistent


def summarize(scores, onsets, cutoff):
    alerts = np.isfinite(scores) & (scores > cutoff)
    yearly = alerts.any(1)
    episodes = (alerts & ~np.c_[np.zeros(len(alerts), bool), alerts[:, :-1]]).sum(1)
    eligible = (ISSUES[None] >= onsets[:, None]) & (
        ISSUES[None] <= onsets[:, None] + 90
    )
    detected = (alerts & eligible).any(1)
    delays = np.where(alerts & eligible, ISSUES[None] - onsets[:, None], np.inf).min(1)
    n = len(scores)
    return {
        "worlds": n,
        "annual_alert_probability": float(yearly.mean()),
        "annual_alert_wilson95": wilson(int(yearly.sum()), n),
        "annual_episode_mean": float(episodes.mean()),
        "detection_within90_fraction_all_worlds": float(detected.mean()),
        "detection_wilson95": wilson(int(detected.sum()), n),
        "coverage": float(np.isfinite(scores[:, 4:]).mean()),
        "median_delay_if_detected": float(np.median(delays[detected]))
        if detected.any()
        else None,
    }


def main():
    setup()
    choice = read(RUN / "representation_selection.json")
    mode = choice["chosen_cell"][-1]
    seed = choice["representative_seed"]
    models = {}
    heads = {}
    hashes = {}
    for kind in ("SUP", "JEPA", "FIXED"):
        parent = f"{kind}-{mode}_{seed}"
        path = RUN / "parents" / parent
        checkpoint = load_checkpoint(path, "selected.json")
        model = MatchedModel()
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models[kind] = model
        heads[kind] = read(path / "head_repair.json")
        hashes[parent] = {
            "selected_receipt": read(path / "selected.json"),
            "head_sha256": sha(path / "head_repair.json"),
        }
    normalization = source_view().normalization
    path = RUN / "monitoring"
    path.mkdir(exist_ok=True)
    save(
        path / "prefit_contract.json",
        {
            "source_sha256": sha(__file__),
            "at_utc": utc(),
            "selected_models": hashes,
            "worlds": 256,
            "calibration_seed": 141160000,
            "evaluation_seed": 141161000,
            "mechanisms": MECHANISMS,
            "policy": "Median of five, annual-max 95th percentile; predeclared DELIVERY_SELECTION.md",
            "monitoring_issues": ISSUES,
            "additional_genuine_stable_history_sessions": 126,
            "coverage_denominator": "47 monitor origins after four initial policy observations, all256 worlds",
            "source_support": "80% recent/old joint factor rows and normalized excitation .01; risk-only separate return support",
            "financial_or_economic_qualification": False,
            "neural_optimizer_updates": 0,
        },
    )
    calibrated, _ = collect_worlds(
        141160000, "stable", 256, models, heads, mode, normalization
    )
    parameters = {}
    for name, values in calibrated.items():
        flat = values.reshape(-1, values.shape[-1])
        flat = flat[np.isfinite(flat).all(1)]
        assert len(flat) > 100
        mean = flat.mean(0)
        cov = np.atleast_2d(np.cov(flat, rowvar=False))
        precision = np.linalg.inv(cov + 0.05 * np.diag(np.maximum(np.diag(cov), 1e-10)))
        scores = statistic(values, mean, precision)
        cutoff = float(np.quantile(np.nanmax(scores, axis=1), 0.95, method="higher"))
        parameters[name] = {"mean": mean, "precision": precision, "cutoff": cutoff}
    save(path / "calibration.json", parameters)
    results = {}
    for world in MECHANISMS:
        values, onsets = collect_worlds(
            141161000, world, 256, models, heads, mode, normalization
        )
        summary = {}
        saved = {"onsets": onsets, "issues": ISSUES}
        for name, changes in values.items():
            p = parameters[name]
            scores = statistic(changes, p["mean"], p["precision"])
            summary[name] = summarize(scores, onsets, p["cutoff"])
            saved[name] = scores
        results[world] = summary
        np.savez_compressed(path / f"{world}.npz", **saved)
        save(
            path / "progress.json",
            {
                "completed_worlds": len(results),
                "planned_worlds": len(MECHANISMS),
                "latest": world,
                "at_utc": utc(),
            },
        )
        print(
            {
                "actual_model_world": world,
                "readouts": {
                    k: round(v["annual_alert_probability"], 3)
                    for k, v in summary.items()
                },
            },
            flush=True,
        )
    save(
        path / "results.json",
        {
            "results": results,
            "selected_information": mode,
            "representative_seed": seed,
            "worlds_per_mechanism": 256,
            "simulated_unknown_onsets": True,
            "same_issued_information": True,
            "risk_only_is_not_identity_evidence": True,
            "omitted_driver_expected_confounding": "constant company function with changing hidden-driver correlation",
            "neural_optimizer_updates": 0,
            "financial_identity_claim": False,
            "at_utc": utc(),
        },
    )
    save(
        path / "complete.json",
        {
            "status": "complete",
            "mechanisms": len(results),
            "neural_updates": 0,
            "at_utc": utc(),
        },
    )


if __name__ == "__main__":
    main()
