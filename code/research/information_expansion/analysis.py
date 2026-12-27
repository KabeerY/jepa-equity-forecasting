"""Post-fit paired summaries and source/support ledgers, without model selection."""

from __future__ import annotations


import numpy as np
import pandas as pd

from .common import RUN, load, save
from .controls import read_samples
from .dataset import TARGETS, View
from .panel import segments


def calendar_blocks(sessions, issues, length=60):
    """Fixed calendar blocks; sparse origins do not become singleton blocks."""
    answer = []
    for part in segments(sessions):
        start = int(part[0])
        for first in range(start, int(part[-1]) + 1, length):
            ids = np.flatnonzero(
                (issues >= first) & (issues < first + length) & (issues <= part[-1])
            )
            if len(ids):
                answer.append(ids)
    return answer


def paired_summary(a, b, issues, sessions):
    """Equal-date errors, paired calendar-block uncertainty; positive gain helps b."""
    valid = np.isfinite(a) & np.isfinite(b)
    dates, inverse, count = np.unique(
        issues[valid], return_inverse=True, return_counts=True
    )
    if not len(dates):
        return {"rows": 0, "dates": 0}
    aa = np.bincount(inverse, weights=a[valid]) / count
    bb = np.bincount(inverse, weights=b[valid]) / count
    blocks = calendar_blocks(sessions, dates)
    rng = np.random.default_rng(141148)
    boot = []
    for _ in range(1000):
        ids = np.concatenate(
            [blocks[k] for k in rng.integers(len(blocks), size=len(blocks))]
        )
        boot.append((aa[ids].mean() - bb[ids].mean()) / max(aa[ids].mean(), 1e-15))
    return {
        "rows": int(valid.sum()),
        "dates": len(dates),
        "calendar_blocks_60_sessions": len(blocks),
        "a_equal_date_loss": float(aa.mean()),
        "b_equal_date_loss": float(bb.mean()),
        "relative_loss_reduction_b_over_a": float(
            (aa.mean() - bb.mean()) / max(aa.mean(), 1e-15)
        ),
        "paired_calendar_block_descriptive_95": np.quantile(boot, [0.025, 0.975]),
        "thin_calendar_support": len(blocks) < 10,
        "inference_scope": "inspected development; fixed nonoverlapping calendar blocks, no multiplicity or untouched-confirmation claim",
    }


def per_row_conditional(beta, data):
    f, r, sigma = data["future_factors"], data["future_returns"], data["risk"]
    valid = np.isfinite(r) & np.isfinite(f).all(2)
    err = (r - np.einsum("ntf,nf->nt", np.nan_to_num(f), beta)) / sigma[:, None]
    n = valid.sum(1)
    return np.divide(
        np.where(valid, err**2, 0).sum(1), n, out=np.full(len(n), np.nan), where=n >= 16
    )


def controls_and_support(population):
    view = View(population)
    source_support, comparisons = {}, {}
    for fold in view.folds:
        data = read_samples(population, fold)
        with np.load(
            view.path / f"{fold}_control_predictions.npz", allow_pickle=False
        ) as z:
            preds = {k: z[k] for k in z.files}
        masks = {
            "relative_volume": data["R"][:, 20] > 0,
            "dollar_volume": data["R"][:, 21] > 0,
            "price_impact": data["R"][:, 22] > 0,
            "opening_gap": data["R"][:, 23] > 0,
            "market_risk_term": (data["R"][:, 63:65] > 0).all(1),
            "any_cashflow_or_capex": (data["R"][:, 36:40] > 0).any(1),
        }
        source_support[fold] = {}
        comparisons[fold] = {}
        for group in np.unique(view.split):
            base = (view.split[data["asset"]] == group) & view.canonical[data["asset"]]
            issue = data["issue"]
            names = np.unique(data["asset"][base])
            source_support[fold][group] = {
                "eligible_canonical_security_rows": int(base.sum()),
                "eligible_issuers": len(set(view.ciks[names])),
                "eligible_issue_dates": len(np.unique(issue[base])),
                "field_available_rows": {
                    k: int((base & m).sum()) for k, m in masks.items()
                },
                "all_added_families_available_rows": int(
                    (base & np.logical_and.reduce(list(masks.values()))).sum()
                ),
                "eras": {},
            }
            for year in sorted(set(s[:4] for s in view.sessions[issue[base]])):
                take = base & np.char.startswith(view.sessions[issue], year)
                source_support[fold][group]["eras"][year] = {
                    "rows": int(take.sum()),
                    "issuers": len(set(view.ciks[data["asset"][take]])),
                    "dates": len(np.unique(issue[take])),
                    "target_observed": dict(
                        zip(
                            TARGETS,
                            np.isfinite(data["targets"][take]).sum(0).tolist(),
                            strict=True,
                        )
                    ),
                }
            # Deliberately no winner selection from these later summaries.
            if fold not in ("calibrate", "development"):
                continue
            pairs = [("C_" + k, "R_" + k) for k in ("ridge", "tree")]
            pairs += [("C_" + k, "C_PLUS_R_MASKS_" + k) for k in ("ridge", "tree")]
            pairs += [
                ("PHYSICAL_CARRY", k)
                for k in (
                    "C_ridge",
                    "R_ridge",
                    "C_tree",
                    "R_tree",
                    "DISCOUNTED252",
                    "RECENT_SHRINK25",
                )
            ]
            groups = {}
            for a, b in pairs:
                result = {}
                for k, target in enumerate(TARGETS):
                    result[target] = paired_summary(
                        (preds[a][base, k] - data["targets"][base, k]) ** 2,
                        (preds[b][base, k] - data["targets"][base, k]) ** 2,
                        issue[base],
                        view.sessions,
                    )
                    if k >= 5:
                        take = base & np.isfinite(data["beta"][:, k - 5])
                        result[target + "_change_with_observed_prior"] = paired_summary(
                            (preds[a][take, k] - data["targets"][take, k]) ** 2,
                            (preds[b][take, k] - data["targets"][take, k]) ** 2,
                            issue[take],
                            view.sessions,
                        )
                result["conditional_response_squared_error_shared_risk"] = (
                    paired_summary(
                        per_row_conditional(
                            preds[a][base, 5:], {k: v[base] for k, v in data.items()}
                        ),
                        per_row_conditional(
                            preds[b][base, 5:], {k: v[base] for k, v in data.items()}
                        ),
                        issue[base],
                        view.sessions,
                    )
                )
                if a.startswith("C_") and b.startswith("R_"):
                    for family, available in masks.items():
                        take = base & available & np.isfinite(data["targets"][:, 4])
                        result["matched_available_" + family + "_activity"] = (
                            paired_summary(
                                (preds[a][take, 4] - data["targets"][take, 4]) ** 2,
                                (preds[b][take, 4] - data["targets"][take, 4]) ** 2,
                                issue[take],
                                view.sessions,
                            )
                        )
                groups[a + "__vs__" + b] = result
            comparisons[fold][group] = groups
    save(f"{population}/era_and_availability_ledger.json", source_support)
    save(f"{population}/paired_controls.json", comparisons)


def provider_identity():
    bars = pd.read_parquet(RUN / "alpaca_probe_bars.parquet")
    anomalies = []
    # These are original claim endpoints frozen by the qualified benchmark.
    cohort = load("original_cohort.json")
    view = View("benchmark")
    legacy = view.legacy
    exits = {}
    for symbol in ("DTV", "MEG", "PCP"):
        j = cohort["tickers"].index(symbol)
        active = np.flatnonzero(legacy.stocks.active[:, j])
        exits[symbol] = str(view.sessions[active[-1]])
        take = bars.ticker.eq(symbol) & bars.date.gt(exits[symbol])
        anomalies.append(
            {
                "requested_symbol": symbol,
                "last_original_active_session": exits[symbol],
                "rows_after_original_claim_exit": int(take.sum()),
                "admit_as_original_security": False,
            }
        )
    pairs = []
    for feed in bars.feed.unique():
        a = bars.loc[bars.feed.eq(feed) & bars.ticker.eq("FB")].set_index("date")
        b = bars.loc[bars.feed.eq(feed) & bars.ticker.eq("META")].set_index("date")
        overlap = a.index.intersection(b.index)
        for year in ("2022", "2026"):
            dates = [d for d in overlap if d.startswith(year)]
            if dates:
                av = a.loc[dates, ["o", "h", "l", "c", "v"]].astype(float).to_numpy()
                bv = b.loc[dates, ["o", "h", "l", "c", "v"]].astype(float).to_numpy()
                pairs.append(
                    {
                        "feed": feed,
                        "year": year,
                        "overlap": len(dates),
                        "exact_duplicate_ohlcv_rows": int(
                            np.equal(av, bv).all(1).sum()
                        ),
                        "identical_close_rows": int(np.equal(av[:, 3], bv[:, 3]).sum()),
                    }
                )
    save(
        "provider_identity_audit.json",
        {
            "exit_checks": anomalies,
            "fb_meta_checks": pairs,
            "inference": "Bars keyed by a historical ticker do not establish claim continuity. Alias/reuse/provider behavior remains unresolved; no Alpaca row is admitted to either training view.",
            "network_requests_added_by_this_audit": 0,
        },
    )


def falsifier_episodes():
    from .falsifiers import READOUTS, WORLDS, wilson

    cutoffs = load("environment_falsifier_calibration.json")["cutoffs"]
    output = {}
    for world in WORLDS:
        output[world] = {}
        with np.load(RUN / f"environment_{world}.npz", allow_pickle=False) as z:
            for name in READOUTS:
                alerts = np.isfinite(z[name]) & (z[name] > cutoffs[name])
                episodes = (
                    alerts & ~np.c_[np.zeros(len(alerts), bool), alerts[:, :-1]]
                ).sum(1)
                detected = (
                    alerts
                    & (z["issues"][None] >= z["onsets"][:, None])
                    & (z["issues"][None] <= z["onsets"][:, None] + 90)
                ).any(1)
                n = len(detected)
                output[world][name] = {
                    "annual_episode_mean": float(episodes.mean()),
                    "annual_episode_range": [int(episodes.min()), int(episodes.max())],
                    "detection_wilson95": wilson(int(detected.sum()), n),
                    "denominator_worlds": n,
                }
    save("environment_episode_uncertainty.json", output)


if __name__ == "__main__":
    for population in ("benchmark", "broad"):
        controls_and_support(population)
    provider_identity()
    falsifier_episodes()
    print({"paired_summaries_and_support": "complete", "new_predictive_fits": 0})
