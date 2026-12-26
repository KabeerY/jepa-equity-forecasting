"""Admit a verified MNST share-unit overlay; rescore frozen conditional outputs."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import torch

from information_expansion.common import PROJECT
from information_expansion.panel import read_prices

from .common import CONFIG, RUN, read, save, setup, sha, utc
from .data import Dataset
from .fit import load_selected
from .readouts import Heads, conditional_error, observations
from .statistics import paired, score_one

ROOT = RUN / "data_quality_audit"
REPAIRED = ROOT / "repaired"


def admit():
    REPAIRED.mkdir(exist_ok=True)
    assert not (REPAIRED / "admission.json").exists()
    base = Dataset("development")
    view, raw = base.view, base.data
    asset = list(view.meta["tickers"]).index("MNST")
    cache = read_prices(
        PROJECT / "data/processed/prices/sp500_stocks.parquet",
        "2026-08-27",
        tickers=["MNST"],
    )
    fresh = []
    for record in read(ROOT / "download_manifest.json")["records"]:
        if record["symbol"] != "MNST":
            continue
        assert record["http"] == 200 and sha(ROOT / record["file"]) == record["sha256"]
        x = read(ROOT / record["file"])["chart"]["result"][0]
        assert x["meta"]["symbol"] == "MNST"
        q = x["indicators"]["quote"][0]
        dates = [
            datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime(
                "%Y-%m-%d"
            )
            for t in x["timestamp"]
        ]
        assert not any(date.startswith("2021") for date in dates)
        fresh.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(dates),
                    **{k: q[k] for k in ("open", "high", "low", "close", "volume")},
                }
            )
        )
    joined = cache.merge(pd.concat(fresh), on="date", suffixes=("_cache", "_fresh"))
    reference = joined.date.le("2020-12-31")
    # Express fresh current-vintage values in the old prefix's fixed unit.
    # No raw return is repaired by thresholding its magnitude.
    ratio = joined.close_fresh / joined.close_cache
    np.testing.assert_allclose(ratio[reference], 0.5, atol=1e-7, rtol=1e-6)
    coherent = np.isclose(ratio, 0.5, atol=1e-7, rtol=1e-6)
    alternate = np.isclose(ratio, 1.0, atol=1e-7, rtol=1e-6)
    assert (coherent | alternate).all()
    for key in ("open", "high", "low", "close"):
        np.testing.assert_allclose(
            joined.loc[alternate, key + "_fresh"],
            joined.loc[alternate, key + "_cache"],
            atol=1e-6,
            rtol=1e-6,
        )
    product = (joined.close_fresh * joined.volume_fresh) / (
        joined.close_cache * joined.volume_cache
    )
    assert abs(product - 1).max() < 0.001
    patches = joined.loc[alternate]
    other = [
        r
        for r in read(ROOT / "overlap_audit.json")["comparisons"]
        if r["symbol"] != "MNST"
    ]
    assert len(other) == 11 and all(r["prices_changed"] == 0 for r in other)
    assert len(patches) == 18 and patches.date.min() >= pd.Timestamp("2026-01-01")
    dates = patches.date.dt.strftime("%Y-%m-%d").tolist()
    indexes = np.array([list(view.sessions).index(date) for date in dates])
    assert raw["issue"].max() + 21 < indexes.min()
    close = np.asarray(view.arrays["close"][:, asset]).copy()
    volume = np.asarray(view.arrays["comparable_volume"][:, asset]).copy()
    close[indexes] *= 2
    volume[indexes] /= 2
    returns = np.asarray(view.arrays["stock"][:, asset, 0]).copy()
    for part in view.parts:
        good = np.isfinite(close[part[1:]]) & np.isfinite(close[part[:-1]])
        returns[part[1:]] = np.where(
            good, close[part[1:]] / close[part[:-1]] - 1, np.nan
        )
    # The admitted overlay changes only18 common-unit quote rows and their
    # derived future responses, never source availability or a price candle.
    y = np.asarray(raw["y"]).copy()
    changed = []
    for row in np.flatnonzero(raw["asset"] == asset):
        origin = int(raw["issue"][row])
        historical = np.asarray(
            view.arrays["stock"][origin - 125 : origin, asset, 0], float
        )
        issue_scale = max(float(np.nanstd(historical)), 0.002)
        old_volume = np.asarray(
            view.arrays["comparable_volume"][origin - 20 : origin, asset], float
        )
        issue_volume = float(np.nansum(old_volume) / np.isfinite(old_volume).sum())
        response = np.stack(
            (
                returns[origin + 1 : origin + 61] / issue_scale,
                np.log(volume[origin + 1 : origin + 61] / issue_volume),
            ),
            -1,
        )
        mask = np.asarray(raw["mask"][row])
        assert np.isfinite(response[mask]).all()
        fixed = np.where(mask, response, 0).astype(np.float32)
        if not np.allclose(fixed, y[row], atol=1e-6, rtol=1e-6):
            changed.append(int(row))
            y[row] = fixed
    changed = np.array(changed, int)
    assert len(changed) > 0
    assert not (np.asarray(raw["issue"])[changed] + 21 >= indexes.min()).any()
    np.save(REPAIRED / "development_y.npy", y)
    np.save(REPAIRED / "changed_rows.npy", changed)
    np.save(REPAIRED / "MNST_common_unit_close.npy", close)
    np.save(REPAIRED / "MNST_common_unit_volume.npy", volume)
    save(
        REPAIRED / "admission.json",
        {
            "at_utc": utc(),
            "source_sha256": sha(__file__),
            "symbol": "MNST",
            "price_multiplier_on_patched_rows": 2,
            "volume_multiplier_on_patched_rows": 0.5,
            "basis": "fixed old-prefix share unit; equivalent to twice fresh current-vintage prices and half fresh volumes",
            "patched_dates": dates,
            "patched_quote_rows": len(dates),
            "changed_response_episodes": len(changed),
            "fresh_prefix_rows_matching_uniform_half_price": int(reference.sum()),
            "maximum_dollar_product_relative_difference": float(abs(product - 1).max()),
            "first_quote_patch": str(view.sessions[indexes.min()]),
            "last_student_issue": str(view.sessions[raw["issue"].max()]),
            "last_20_session_maturity": str(view.sessions[raw["issue"].max() + 21]),
            "training_selection_calibration_and_all_history_inputs_changed": False,
            "all_1_5_20_forecasts_targets_and_calibration_changed": False,
            "availability_masks_and_cohort_changed": False,
            "new_optimizer_updates": 0,
            "original_results_sha256": sha(RUN / "results.json"),
            "current_vintage_and_survivorship_caveats_retained": True,
            "issuer_split_source": "https://investors.monsterbevcorp.com/news-releases/news-release-details/monster-beverage-declares-two-one-stock-split",
            "other_11_split_marked_companies": "all292 overlapping closes identical in each cached/fresh comparison",
        },
    )


def score():
    cfg = read(CONFIG)
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    data = datasets["development"]
    y = np.load(REPAIRED / "development_y.npy", mmap_mode="r")
    rows = np.load(REPAIRED / "changed_rows.npy")
    # Only future response measurements differ. Histories, origins, states,
    # issuers, fitting/selection and all marginal forecasts stay byte-identical.
    data.data["y"] = y
    primary, tables = {}, {}
    names = [f"{arm}_{seed}" for seed in cfg["seeds"] for arm in cfg["arms"]]
    names.extend(f"RAW_{seed}" for seed in cfg["seeds"])
    replay_checks = []
    for name in names:
        original = None
        if not name.startswith("RAW_"):
            original, _ = load_selected(name)
        for kind in (
            ("convergence",)
            if name.startswith("RAW_")
            else ("original", "replacement", "convergence")
        ):
            folder = (
                RUN / "readouts" / name
                if kind != "convergence"
                else RUN / "head_convergence" / name
            )
            forecasts, losses = {}, {}
            for fold in datasets:
                file = folder / (
                    f"{fold}_{kind}.npz"
                    if kind != "convergence"
                    else f"{fold}_predictions.npz"
                )
                with np.load(file) as z:
                    forecasts[fold], losses[fold] = (
                        z["forecast"],
                        z["conditional_mse"].copy(),
                    )
            batch = observations(data, rows)
            with torch.no_grad():
                if name.startswith("RAW_"):
                    state = np.asarray(data.data["R"][rows])
                else:
                    with np.load(
                        RUN / f"readouts/{name}/development_original.npz"
                    ) as z:
                        state = z["state"][rows]
                if kind == "original":
                    prediction = original.conditional(torch.tensor(state), batch["f"])
                else:
                    path = folder / (
                        "selected.pt"
                        if kind == "convergence"
                        else "replacement_head.pt"
                    )
                    checkpoint = torch.load(
                        path, map_location="cpu", weights_only=False
                    )
                    model = Heads(checkpoint["width"], checkpoint["raw"])
                    model.load_state_dict(checkpoint["model"])
                    model.eval()
                    z = np.clip(
                        (state - checkpoint["input_mean"]) / checkpoint["input_scale"],
                        -10,
                        10,
                    ).astype(np.float32)
                    _, prediction = model(torch.tensor(z), batch["f"])
                # Same predictions must reproduce the old measurements too.
                old = Dataset("development")
                old_error = conditional_error(prediction, observations(old, rows))
                np.testing.assert_allclose(
                    old_error, losses["development"][rows], rtol=1e-5, atol=1e-5
                )
                losses["development"][rows] = conditional_error(prediction, batch)
            label = name + "_" + kind + "_units_repaired"
            tables[label] = score_one(
                label,
                forecasts,
                losses,
                datasets,
                read(RUN / "results.json")["df"],
                primary,
            )
            old_label = (
                name
                if name.startswith("RAW_") and kind == "replacement"
                else name + "_" + kind
            )
            old_scores = read(RUN / f"scores/{old_label}.json")
            for fold, groups in old_scores["folds"].items():
                for group, values in groups.items():
                    for year, value in values["years"].items():
                        assert (
                            tables[label]["folds"][fold][group]["years"][year][
                                "forecast"
                            ]
                            == value["forecast"]
                        )
            replay_checks.append(
                {
                    "parent": name,
                    "kind": kind,
                    "old_response_score_replayed": True,
                    "all_forecast_scores_identical": True,
                }
            )
    comparisons = {}
    for kind in ("original", "replacement", "convergence"):
        for a, b in (("J", "D"), ("J", "F"), ("F", "D"), ("P", "D")):
            left = np.stack(
                [
                    primary[f"{a}_{s}_{kind}_units_repaired"]["conditional"]
                    for s in cfg["seeds"]
                ]
            )
            right = np.stack(
                [
                    primary[f"{b}_{s}_{kind}_units_repaired"]["conditional"]
                    for s in cfg["seeds"]
                ]
            )
            dates = primary[f"{a}_{cfg['seeds'][0]}_{kind}_units_repaired"]["issues"]
            comparisons[f"{kind}_{a}_vs_{b}"] = paired(
                left, right, dates, 126, 0.975 if a == "J" else 0.95, 5000
            )
    arm_table = {
        arm: {
            kind: float(
                np.mean(
                    [
                        tables[f"{arm}_{s}_{kind}_units_repaired"]["folds"][
                            "development"
                        ]["fit"]["years"]["all"]["conditional_mse_composite"]
                        for s in cfg["seeds"]
                    ]
                )
            )
            for kind in ("original", "replacement", "convergence")
        }
        for arm in cfg["arms"]
    }
    positive = all(
        comparisons[f"{kind}_J_vs_{b}"]["gain_percent"] >= 1
        and comparisons[f"{kind}_J_vs_{b}"]["interval_percent"][0] > 0
        for kind in ("original", "convergence")
        for b in ("D", "F")
    )
    save(
        REPAIRED / "results.json",
        {
            "at_utc": utc(),
            "scope": "verified unit correction after inspection; frozen models, unchanged inputs/cohort/forecasts; original corrupt measurement scores retained",
            "arm_conditional_mse": arm_table,
            "comparisons": comparisons,
            "learned_target_positive": positive,
            "all_marginal_forecast_scores_identical": True,
            "optimizer_updates": 0,
            "replay_checks": replay_checks,
            "original_primary_results_superseded_for_response_measurements": True,
        },
    )
    print(read(REPAIRED / "results.json"), flush=True)


if __name__ == "__main__":
    setup()
    REPAIRED.mkdir(exist_ok=True)
    save(
        REPAIRED / "contract.json",
        {
            "at_utc": utc(),
            "source_sha256": sha(__file__),
            "coverage_contract_sha256": sha(ROOT / "coverage_contract.json"),
            "download_manifest_sha256": sha(ROOT / "download_manifest.json"),
            "original_results_sha256": sha(RUN / "results.json"),
            "selected_students": {
                str(p.relative_to(RUN)): sha(p)
                for p in (RUN / "parents").glob("*/selected.json")
            },
            "scope": "post-inspection measurement repair only; no optimization or selection",
        },
    )
    admit()
    score()
