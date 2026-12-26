"""Finite matched evidence, equal-date scores and paired calendar uncertainty."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from information_expansion.analysis import calendar_blocks, paired_summary
from information_expansion.common import RUN as BASE
from information_expansion.controls import date_mean, read_samples
from information_expansion.dataset import TARGETS

from .common import CONFIG, RUN, read, save, sha, utc
from .data import source_view
from .probability import HORIZONS, score_rows
from .schedule import WEIGHTS
from .selection import select_representation


def conditional_rows(pred, data):
    factors = data["future_factors"]
    r = data["future_returns"]
    sigma = data["risk"]
    mean = np.einsum("ntf,nf->nt", np.nan_to_num(factors), pred[:, 5:])
    valid = np.isfinite(r) & np.isfinite(factors).all(2)
    z = (r - mean) / sigma[:, None]
    count = valid.sum(1)
    mse = np.divide(
        np.where(valid, z * z, 0).sum(1),
        count,
        out=np.full(len(r), np.nan),
        where=count >= 16,
    )
    logscore = np.divide(
        np.where(valid, 4 * np.log1p(z * z / 5) + np.log(sigma[:, None]), 0).sum(1),
        count,
        out=np.full(len(r), np.nan),
        where=count >= 16,
    )
    return mse, logscore


def rank_correlation(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 10:
        return np.nan
    x = rankdata(a[valid])
    y = rankdata(b[valid])
    x -= x.mean()
    y -= y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    return float(x @ y / denom) if denom > 1e-10 else np.nan


def point_scores(pred, data, take, scale, ranks=False):
    output = {}
    issues = data["issue"]
    truth = data["targets"]
    valid = np.isfinite(truth) & np.isfinite(pred)
    weighted = (
        np.where(valid, ((pred - np.nan_to_num(truth)) / scale) ** 2, 0) * WEIGHTS
    )
    weights = valid * WEIGHTS
    dates = np.unique(issues[take])
    aggregate = []
    for issue in dates:
        mask = take & (issues == issue)
        if weights[mask].sum():
            aggregate.append(weighted[mask].sum() / weights[mask].sum())
    output["equal_date_aggregate_valid_channel_loss"] = (
        float(np.mean(aggregate)) if aggregate else None
    )
    for k, name in enumerate(TARGETS):
        good = take & valid[:, k]
        error = pred[good, k] - truth[good, k]
        date = issues[good]
        value = {
            "mse": date_mean(error**2, date),
            "normalized_mse": date_mean((error / scale[k]) ** 2, date),
            "mae": date_mean(abs(error), date),
            "rows": int(good.sum()),
            "dates": len(np.unique(date)),
        }
        if k >= 5:
            prior = data["beta"][:, k - 5]
            observed = good & np.isfinite(prior)
            err = pred[observed, k] - truth[observed, k]
            value["observed_prior_change_mse"] = date_mean(err**2, issues[observed])
            value["observed_prior_change_rows"] = int(observed.sum())
            carry = (prior[observed] - truth[observed, k]) ** 2
            value["observed_prior_carry_mse"] = date_mean(carry, issues[observed])
            if ranks:
                level = []
                change = []
                for issue in dates:
                    ids = np.flatnonzero(good & (issues == issue))
                    level.append(rank_correlation(pred[ids, k], truth[ids, k]))
                    ids = np.flatnonzero(observed & (issues == issue))
                    change.append(
                        rank_correlation(
                            pred[ids, k] - prior[ids], truth[ids, k] - prior[ids]
                        )
                    )
                value["cross_sectional_level_rankic"] = (
                    float(np.nanmean(level)) if np.isfinite(level).any() else None
                )
                value["cross_sectional_within_issuer_change_rankic"] = (
                    float(np.nanmean(change)) if np.isfinite(change).any() else None
                )
        output[name] = value
    mse, nll = conditional_rows(pred, data)
    output["conditional_response_fixed_risk"] = {
        "standardized_squared_error": date_mean(mse[take], issues[take]),
        "student_nll_omitting_shared_constant": date_mean(nll[take], issues[take]),
        "rows": int((take & np.isfinite(mse)).sum()),
    }
    return output


def paired_absolute(a, b, issues, sessions):
    valid = np.isfinite(a) & np.isfinite(b)
    dates, inverse, count = np.unique(
        issues[valid], return_inverse=True, return_counts=True
    )
    if not len(dates):
        return {"rows": 0, "dates": 0}
    delta = np.bincount(inverse, weights=a[valid] - b[valid]) / count
    blocks = calendar_blocks(sessions, dates)
    rng = np.random.default_rng(141171)
    sampled = []
    for _ in range(1000):
        ids = np.concatenate(
            [blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]
        )
        sampled.append(delta[ids].mean())
    return {
        "positive_means_b_has_lower_loss": float(delta.mean()),
        "descriptive_calendar_block95": np.quantile(sampled, [0.025, 0.975]),
        "dates": len(dates),
        "rows": int(valid.sum()),
        "calendar_blocks60": len(blocks),
        "nll_differences_are_nats_not_relative_percentages": True,
    }


def main():
    cfg = read(CONFIG)
    view = source_view()
    norm = read(RUN / "normalization.json")
    scale = np.asarray(norm["target_scale"])
    path = RUN / "evaluation"
    path.mkdir(exist_ok=True)
    save(
        path / "contract.json",
        {
            "source_sha256": sha(__file__),
            "at_utc": utc(),
            "selection_source_sha256": sha(
                __import__("behavior_completion.selection", fromlist=["x"]).__file__
            ),
            "later_scores_select_nothing": True,
            "seed_average": "average individual losses, not an ensemble forecast",
            "point_uncertainty": "paired60-session calendar blocks, no bridge across2021",
            "marginal_nll": "absolute paired nats, not percent when negative",
        },
    )
    choice = select_representation()
    models = {
        f"{cell}_{seed}": ("parent", cell, seed)
        for seed in cfg["seeds"]
        for cell in cfg["cells"]
    }
    for name in (
        "C_ridge",
        "R_ridge",
        "C_tree",
        "R_tree",
        "C_PLUS_R_MASKS_ridge",
        "C_PLUS_R_MASKS_tree",
        "PHYSICAL_CARRY",
        "DISCOUNTED252",
        "RECENT_SHRINK25",
    ):
        models[name] = ("legacy", name, None)
    for name in ("RMS_EWMA", "RMS_CARRY20", "HAR_PERSIST", "FACTOR_MEAN"):
        models[name] = ("reference", name, None)
    summaries = {name: {} for name in models}
    development = {}
    fold_data = {}
    for fold in ("select", "calibrate", "development"):
        data = read_samples("broad", fold)
        fold_data[fold] = data
        old = np.load(
            BASE / "broad" / f"{fold}_control_predictions.npz", allow_pickle=False
        )
        ref = np.load(RUN / "baselines" / f"{fold}_predictions.npz", allow_pickle=False)
        for name, (kind, cell, seed) in models.items():
            heads = ("original", "repaired") if kind == "parent" else ("original",)
            for head in heads:
                if kind == "parent":
                    file = (
                        RUN
                        / "parents"
                        / name
                        / f"{fold}_{'outputs' if head == 'original' else 'head_repair'}.npz"
                    )
                    with np.load(file, allow_pickle=False) as z:
                        pred = z["observable"]
                else:
                    pred = (old if kind == "legacy" else ref)[name]
                result = {}
                for group in np.unique(view.split):
                    take = (view.split[data["asset"]] == group) & view.canonical[
                        data["asset"]
                    ]
                    result[group] = point_scores(
                        pred, data, take, scale, ranks=(fold == "development")
                    )
                summaries[name].setdefault(head, {})[fold] = result
                if fold == "development":
                    development[(name, head)] = pred
                if kind == "parent" and fold == "select" and head == "original":
                    expected = read(RUN / "parents" / name / "complete.json")[
                        "selection_loss"
                    ]
                    assert (
                        abs(
                            expected
                            - result["fit"]["equal_date_aggregate_valid_channel_loss"]
                        )
                        < 1e-8
                    )
        old.close()
        ref.close()
        print({"point_evaluation_fold": fold, "models": len(models)}, flush=True)
    save(path / "point_scores.json", summaries)
    data = fold_data["development"]
    paired = {}
    contrasts = [
        ("SUP-C", "SUP-R"),
        ("SUP-C", "JEPA-C"),
        ("SUP-R", "JEPA-R"),
        ("SUP-C", "FIXED-C"),
        ("SUP-R", "FIXED-R"),
        ("FIXED-C", "JEPA-C"),
        ("FIXED-R", "JEPA-R"),
    ]
    for head in ("original", "repaired"):
        paired[head] = {}
        for a, b in contrasts:
            a_pred = [development[(f"{a}_{s}", head)] for s in cfg["seeds"]]
            b_pred = [development[(f"{b}_{s}", head)] for s in cfg["seeds"]]
            loss_a = np.mean([(p - data["targets"]) ** 2 for p in a_pred], axis=0)
            loss_b = np.mean([(p - data["targets"]) ** 2 for p in b_pred], axis=0)
            conditional_a = np.mean(
                [conditional_rows(p, data)[0] for p in a_pred], axis=0
            )
            conditional_b = np.mean(
                [conditional_rows(p, data)[0] for p in b_pred], axis=0
            )
            groups = {}
            for group in np.unique(view.split):
                take = (view.split[data["asset"]] == group) & view.canonical[
                    data["asset"]
                ]
                values = {}
                for k, target in enumerate(TARGETS):
                    values[target] = paired_summary(
                        loss_a[take, k],
                        loss_b[take, k],
                        data["issue"][take],
                        view.sessions,
                    )
                    if k >= 5:
                        observed = take & np.isfinite(data["beta"][:, k - 5])
                        values[target + "_change_observed_prior"] = paired_summary(
                            loss_a[observed, k],
                            loss_b[observed, k],
                            data["issue"][observed],
                            view.sessions,
                        )
                values["conditional_response"] = paired_summary(
                    conditional_a[take],
                    conditional_b[take],
                    data["issue"][take],
                    view.sessions,
                )
                values["seed_effect_percent"] = {}
                for k, target in enumerate(TARGETS):
                    gains = []
                    for pa, pb in zip(a_pred, b_pred, strict=True):
                        la = date_mean(
                            ((pa[take, k] - data["targets"][take, k]) ** 2),
                            data["issue"][take],
                        )
                        lb = date_mean(
                            ((pb[take, k] - data["targets"][take, k]) ** 2),
                            data["issue"][take],
                        )
                        gains.append(100 * (1 - lb / la))
                    values["seed_effect_percent"][target] = {
                        "values": gains,
                        "mean": float(np.mean(gains)),
                        "std": float(np.std(gains, ddof=1)),
                    }
                groups[group] = values
            paired[head][a + "__vs__" + b] = groups
    save(path / "paired_points.json", paired)
    # Fixed, issue-known high-volatility regime uses a fit-calendar threshold.
    fit_start, fit_end = view.folds["fit"]
    fit_dates = (view.sessions >= fit_start) & (view.sessions <= fit_end)
    vol_threshold = float(np.nanquantile(view.arrays["context"][fit_dates, 3], 0.9))
    probabilistic = {}
    prob_cache = {}
    names = [n for n, v in models.items() if v[0] == "parent"] + [
        "ZERO_EWMA",
        "FACTOR_EWMA",
    ]
    for name in names:
        folder = RUN / "probability" / name
        df = read(folder / "readout.json")["df"]
        probabilistic[name] = {
            "stored_scores": read(folder / "scores.json"),
            "year_and_regime": {},
        }
        for fold in ("calibrate", "development"):
            d = fold_data[fold]
            with np.load(folder / f"{fold}_distributions.npz", allow_pickle=False) as z:
                mu = z["location"]
                raw = z["raw_scale"]
                cal = z["calibrated_scale"]
            issue = d["issue"]
            years = np.array([s[:4] for s in view.sessions[issue]])
            high = view.arrays["context"][issue - 1, 3] >= vol_threshold
            slices = {str(y): years == y for y in np.unique(years)} | {
                "high_past_equity_vol": high,
                "ordinary_past_equity_vol": ~high,
            }
            if fold == "development":
                prob_cache[name] = (mu, raw, cal, df)
            for group in np.unique(view.split):
                groupmask = (view.split[d["asset"]] == group) & view.canonical[
                    d["asset"]
                ]
                for regime, regime_mask in slices.items():
                    take = groupmask & regime_mask
                    values = {}
                    for k, h in enumerate(HORIZONS):
                        good = (
                            take
                            & np.isfinite(d["targets"][:, k])
                            & np.isfinite(mu[:, k])
                        )
                        stats = score_rows(
                            d["targets"][good, k], mu[good, k], cal[good, k], df
                        )
                        values[str(h)] = {
                            key: date_mean(val, issue[good])
                            for key, val in stats.items()
                        }
                        values[str(h)]["rows"] = int(good.sum())
                        values[str(h)]["dates"] = len(np.unique(issue[good]))
                    probabilistic[name]["year_and_regime"][
                        f"{fold}/{group}/{regime}"
                    ] = values
    save(
        path / "probabilistic_scores_and_slices.json",
        {
            "models": probabilistic,
            "fit_only_high_vol_threshold": vol_threshold,
            "2020_calibration_slices_are_in_calibration": True,
        },
    )
    probability_pairs = {}
    for a, b in contrasts:
        groups = {}
        for group in np.unique(view.split):
            take = (view.split[data["asset"]] == group) & view.canonical[data["asset"]]
            values = {}
            for k, h in enumerate(HORIZONS):
                for score_name in ("nll", "crps", "direction_brier"):
                    aa = []
                    bb = []
                    for seed in cfg["seeds"]:
                        for cell, store in ((a, aa), (b, bb)):
                            mu, raw, cal, df = prob_cache[f"{cell}_{seed}"]
                            store.append(
                                score_rows(
                                    data["targets"][take, k],
                                    mu[take, k],
                                    cal[take, k],
                                    df,
                                )[score_name]
                            )
                    values[f"{h}/{score_name}"] = paired_absolute(
                        np.mean(aa, 0),
                        np.mean(bb, 0),
                        data["issue"][take],
                        view.sessions,
                    )
            groups[group] = values
        probability_pairs[a + "__vs__" + b] = groups
    save(path / "paired_probability.json", probability_pairs)
    fit_data = read_samples("broad", "fit")
    fm = view.fit[fit_data["asset"]] & view.canonical[fit_data["asset"]]
    direction_reference = {}
    for k, h in enumerate(HORIZONS):
        fit_ok = fm & np.isfinite(fit_data["targets"][:, k])
        probability_up = date_mean(
            (fit_data["targets"][fit_ok, k] > 0).astype(float),
            fit_data["issue"][fit_ok],
        )
        groups = {}
        for group in np.unique(view.split):
            take = (
                (view.split[data["asset"]] == group)
                & view.canonical[data["asset"]]
                & np.isfinite(data["targets"][:, k])
            )
            truth = (data["targets"][take, k] > 0).astype(float)
            groups[group] = {
                "constant_fit_probability_up": probability_up,
                "direction_brier": date_mean(
                    (truth - probability_up) ** 2, data["issue"][take]
                ),
                "direction_accuracy": date_mean(
                    (truth == (probability_up > 0.5)).astype(float), data["issue"][take]
                ),
                "rows": int(take.sum()),
            }
        direction_reference[str(h)] = groups
    save(path / "fit_base_direction_reference.json", direction_reference)
    save(
        path / "complete.json",
        {
            "status": "complete",
            "parent_models": 30,
            "point_references": 13,
            "probability_references": 2,
            "selection": choice["parent"],
            "neural_updates": 0,
            "at_utc": utc(),
        },
    )
    print(
        {
            "evaluation": "complete",
            "selected_neural": choice["parent"],
            "late_outcomes_selected_nothing": True,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
