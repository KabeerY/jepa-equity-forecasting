"""Outcome-blind dated acquisitions and separately reserved relationships."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from information_expansion.panel import read_prices

from .common import PROJECT, RUN, read, save, sha, utc

REGISTER = (
    PROJECT / "docs/research_examples/2026-11-16/final_campaign/M6_CASE_REGISTER.json"
)


@torch.no_grad()
def physical_profiles(forecaster, times, assets):
    times, assets = np.asarray(times, int), np.asarray(assets, int)
    beta, intercept, total = [], [], []
    normal = read(RUN / "target_normalization.json")
    for first in range(0, len(times), 256):
        t, a = times[first : first + 256], assets[first : first + 256]
        history = {
            k: torch.as_tensor(v, device=forecaster.device)
            for k, v in forecaster.source.history(
                t, a, forecaster.view, forecaster.spec["history"]
            ).items()
        }
        raw = np.asarray(forecaster.prior[t, a])

        def tensor(x):
            return torch.tensor(
                np.asarray(x), device=forecaster.device, dtype=torch.float32
            )

        batch = {
            "history": history,
            "prior": tensor(forecaster.normal_prior[t, a]),
            "prior_mask": torch.tensor(np.isfinite(raw), device=forecaster.device),
            "sigma_daily": tensor(np.maximum(np.exp(raw[:, 0]), 0.0001)),
            "beta": tensor(np.nan_to_num(raw[:, 2:5], nan=0)),
            "factor_rms": tensor(np.exp(raw[:, 5:8])),
        }
        model = forecaster.model
        state, anchor, revision, code, decoded = model.codes(batch)
        correction = model.conditional(decoded)[:, 2].cpu().numpy()
        coefficients = (
            np.nan_to_num(raw[:, 2:5], nan=0)
            + np.exp(raw[:, 0, None] - raw[:, 5:8]) * correction[:, 1:4]
        )
        beta.append(coefficients)
        out = model(batch)
        intercept.append(
            (out["weights"][:, 2] * out["location"][:, 2]).sum(-1).cpu().numpy()
            + np.exp(raw[:, 0]) * np.sqrt(20) * correction[:, 0]
        )
        risk = model.risk_activity(decoded[:, 2])[:, 0].cpu().numpy()
        total.append(
            np.exp(
                raw[:, 0] + normal["risk"]["center"] + normal["risk"]["scale"] * risk
            )
        )
    return {
        "beta": np.concatenate(beta),
        "intercept20": np.concatenate(intercept),
        "total_risk_daily": np.concatenate(total),
    }


def reserved_relationships(source):
    frame = read_prices(
        PROJECT / "data/processed/prices/market_context.parquet",
        "2026-08-27",
        tickers=["XLK", "XLF", "XLE"],
    )
    prices = frame.pivot(index="date", columns="ticker", values="close").reindex(
        pd.to_datetime(source.sessions)
    )
    returns = np.full(prices.shape, np.nan)
    for part in source.parts:
        returns[part] = np.log(
            prices.iloc[part] / prices.iloc[part].shift(1)
        ).to_numpy()
    return prices.columns.tolist(), returns


def partial_correlations(company, sector, drivers):
    valid = (
        np.isfinite(company) & np.isfinite(sector).all(1) & np.isfinite(drivers).all(1)
    )
    if valid.sum() < 80:
        return {"status": "insufficient_evidence", "rows": int(valid.sum())}
    x = np.column_stack((np.ones(valid.sum()), drivers[valid]))
    outcomes = np.column_stack((company[valid], sector[valid]))
    residual = outcomes - x @ np.linalg.lstsq(x, outcomes, rcond=1e-8)[0]
    correlation = np.corrcoef(residual, rowvar=False)[0, 1:]
    return {
        "status": "observed_retrospective_relationship",
        "rows": int(valid.sum()),
        "partial_correlations": correlation.tolist(),
    }


def run(models):
    registry = read(REGISTER)
    result = {
        "at": utc(),
        "register_sha256": sha(REGISTER),
        "cases": [],
        "selected_using_alerts": False,
        "economic_identity_qualified": False,
        "status": "case evidence only; controls have unknown economic-change labels",
        "direct_reserved_ETFs_in_training": False,
        "lineage_limit": "broad market/QQQ training proxies overlap economically with reserved sectors; not independent causal validation",
    }
    first = next(iter(models.values()))
    source = first.source
    sector_names, sectors = reserved_relationships(source)
    drivers = np.asarray(source.arrays["log_drivers"])
    returns = np.load(RUN / "physical/log_returns.npy", mmap_mode="r")
    for case in registry["cases"]:
        event = np.searchsorted(source.sessions, case["completion_date"])
        record = {"economic_event": case, "financial_assessments": []}
        for symbol in (case["symbol"], case["control"]):
            found = np.flatnonzero(first.names == symbol)
            if len(found) != 1:
                record["financial_assessments"].append(
                    {"symbol": symbol, "status": "unsupported"}
                )
                continue
            asset = int(found[0])
            before = np.arange(max(0, event - 126), event)
            after = np.arange(event, min(len(source.sessions), event + 126))
            entry = {
                "symbol": symbol,
                "issuer_role": str(source.roles[asset]),
                "is_matched_comparator": symbol == case["control"],
                "economic_change_label": "completed acquisition"
                if symbol == case["symbol"]
                else "unknown",
                "reserved_relationships": {},
                "models": {},
            }
            for label, times in (("before", before), ("after", after)):
                relation = partial_correlations(
                    returns[times, asset], sectors[times], drivers[times]
                )
                relation["sector_order"] = sector_names
                entry["reserved_relationships"][label] = relation
            # Fixed, completed-window evaluations; no new fitted neural head.
            anchors = np.asarray([event - 1, event + 30, event + 60, event + 90], int)
            anchors = anchors[(anchors >= 503) & (anchors + 60 < len(source.sessions))]
            if len(anchors) < 2 or any(
                not first.eligibility(int(t), asset)[0] for t in anchors
            ):
                entry["status"] = "insufficient_history_or_excitation"
            else:
                entry["status"] = "supported_response_diagnostic"
                for name, forecaster in models.items():
                    profile = physical_profiles(
                        forecaster, anchors, np.full(len(anchors), asset)
                    )
                    results = []
                    for j, t in enumerate(anchors):
                        old = profile["beta"][0]
                        recent = profile["beta"][j]
                        comparisons = []
                        for offset in (0, 30):
                            rows = np.arange(t + 1 + offset, t + 31 + offset)
                            actual = np.asarray(returns[rows, asset])
                            f = drivers[rows]
                            valid = np.isfinite(actual) & np.isfinite(f).all(1)
                            excitation = (
                                np.linalg.eigvalsh(
                                    np.cov(
                                        f[valid] / np.array([0.01, 0.006, 0.005]),
                                        rowvar=False,
                                    )
                                ).min()
                                if valid.sum() >= 24
                                else 0
                            )
                            support = valid.sum() >= 24 and excitation >= 0.05
                            denominator = max(
                                float(np.exp(forecaster.prior[t, asset, 1])), 1e-4
                            )
                            comparisons.append(
                                {
                                    "future_disjoint_window": offset // 30 + 1,
                                    "rows": int(valid.sum()),
                                    "status": "supported"
                                    if support
                                    else "insufficient_evidence",
                                    "old_exposure_MSE": float(
                                        np.mean(
                                            (
                                                (actual[valid] - f[valid] @ old)
                                                / denominator
                                            )
                                            ** 2
                                        )
                                    )
                                    if support
                                    else None,
                                    "recent_exposure_MSE": float(
                                        np.mean(
                                            (
                                                (actual[valid] - f[valid] @ recent)
                                                / denominator
                                            )
                                            ** 2
                                        )
                                    )
                                    if support
                                    else None,
                                }
                            )
                        results.append(
                            {
                                "issue": str(source.sessions[t]),
                                "beta": recent.tolist(),
                                "comparisons": comparisons,
                            }
                        )
                    entry["models"][name] = {
                        "frozen_physical_response": results,
                        "interpretation": "Frozen linear sensitivities tested on two independent future 30-session return windows, not 30-session issued forecasts or causal business labels",
                    }
            record["financial_assessments"].append(entry)
        result["cases"].append(record)
    save(RUN / "M6/economic_cases.json", result)
    return result
