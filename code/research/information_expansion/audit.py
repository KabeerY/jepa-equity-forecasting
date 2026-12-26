"""Independent reconstruction checks for the preparation, not new scientific selection."""

from __future__ import annotations

import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

from .common import PROJECT, RUN, load, save, sha
from .controls import read_samples
from .dataset import TARGETS, View
from .falsifiers import READOUTS, WORLDS, monitor, panel
from .panel import read_prices


def replay_controls(population):
    view = View(population)
    checked, scores, closed_forms = 0, 0, 0
    fit = read_samples(population, "fit")
    fm = view.fit[fit["asset"]] & view.canonical[fit["asset"]]
    for mode in ("C", "C_PLUS_R_MASKS", "R"):
        model = joblib.load(view.path / "control_models" / f"{mode}.joblib")
        tr = model["input_transform"]

        def raw(data):
            if mode != "C_PLUS_R_MASKS":
                return data[mode]
            x = data["C"].copy()
            columns = [*range(20, 24), *range(36, 40), 63, 64, *range(115, 119)]
            x[:, columns] = data["R"][:, columns]
            return x

        def design(data):
            x = raw(data).astype(float)
            return np.c_[
                np.ones(len(x)),
                ((x[:, tr["keep"]] - tr["center"][tr["keep"]]) / tr["scale"]).clip(
                    -10, 10
                ),
            ]

        design_fit = design(fit)[fm]
        for k in (2, 3, 5):
            name = TARGETS[k]
            y = fit["targets"][fm, k].copy()
            if k >= 5:
                y -= np.nan_to_num(fit["beta"][fm, k - 5])
            y = (y - model["mean"][k]) / model["scale"][k]
            ok = np.isfinite(y)
            issue, inv, counts = np.unique(
                fit["issue"][fm][ok], return_inverse=True, return_counts=True
            )
            w = 1 / counts[inv]
            w /= w.sum()
            x = design_fit[ok]
            alpha = load(f"{population}/observable_controls.json")["models"][
                mode + "_ridge"
            ]["selected_penalties"][name]
            penalty = np.eye(x.shape[1]) * alpha
            penalty[0, 0] = 0
            coefficient = np.linalg.solve(
                x.T @ (w[:, None] * x) + penalty, x.T @ (w * y[ok])
            )
            np.testing.assert_allclose(
                coefficient, model["targets"][name]["ridge"], atol=1e-9, rtol=1e-9
            )
            closed_forms += 1
        for fold in ("select", "calibrate", "development"):
            data = read_samples(population, fold)
            ids = np.linspace(
                0, len(data["asset"]) - 1, min(31, len(data["asset"])), dtype=int
            )
            x = design({k: v[ids] for k, v in data.items()})
            with np.load(
                view.path / f"{fold}_control_predictions.npz", allow_pickle=False
            ) as z:
                for k, name in enumerate(TARGETS):
                    head = model["targets"][name]
                    for kind in ("ridge", "tree"):
                        pred = (
                            x @ head[kind]
                            if kind == "ridge"
                            else head[kind].predict(x[:, 1:])
                        )
                        pred = pred * model["scale"][k] + model["mean"][k]
                        if k >= 5:
                            pred += np.nan_to_num(data["beta"][ids, k - 5])
                        np.testing.assert_allclose(
                            pred, z[mode + "_" + kind][ids, k], rtol=1e-10, atol=1e-10
                        )
                        checked += len(ids)
                # Independent equal-calendar MSE and rank calculation.
                group = "fit"
                take = (view.split[data["asset"]] == group) & view.canonical[
                    data["asset"]
                ]
                for kind in ("ridge", "tree"):
                    record = load(f"{population}/observable_controls.json")["models"][
                        mode + "_" + kind
                    ]["folds"][fold][group]["observable"]
                    scale = np.asarray(
                        load(f"{population}/target_normalization.json")[
                            "absolute_target_scale"
                        ]
                    )
                    for k, name in enumerate(TARGETS):
                        ok = take & np.isfinite(data["targets"][:, k])
                        err = (
                            z[mode + "_" + kind][ok, k] - data["targets"][ok, k]
                        ) / scale[k]
                        df = pd.DataFrame({"issue": data["issue"][ok], "loss": err**2})
                        score = df.groupby("issue").loss.mean().mean()
                        assert abs(score - record[name]["normalized_mse"]) < 1e-10
                        scores += 1
    return {
        "replayed_prediction_numbers": checked,
        "independent_equal_date_scores": scores,
        "independent_closed_form_ridge_checks": closed_forms,
    }


def main():
    contract = load("observable_control_contract_v2.json")
    for name, digest in contract["dataset_hashes"].items():
        assert sha(RUN / name) == digest, name
    for name, digest in contract["source_files"].items():
        assert sha(PROJECT / name) == digest, name
    populations = {}
    originals = set(load("original_cohort.json")["ciks"])
    for pop in ("benchmark", "broad"):
        view = View(pop)
        assert not any(s[:4] == "2021" for s in view.sessions)
        normal = load(f"{pop}/normalization.json")
        assert normal["fit_end"] == view.folds["fit"][1]
        assert set(normal["fit_ciks"]) == set(view.ciks[view.fit & view.canonical])
        if pop == "broad":
            assert not set(normal["fit_ciks"]) & originals
        for name, info in view.meta["files"].items():
            assert sha(view.path / name) == info["sha256"], name
        rowcount = 0
        for fold in view.folds:
            d = read_samples(pop, fold)
            assert np.isfinite(d["C"]).all() and np.isfinite(d["R"]).all()
            assert d["C"].shape == d["R"].shape
            assert (
                view.segment[d["issue"] - 126] == view.segment[d["source_maturity"]]
            ).all()
            assert (d["source_maturity"] == d["issue"] + 21).all()
            assert (view.sessions[d["source_maturity"]] <= view.folds[fold][1]).all()
            rowcount += len(d["issue"])
            if pop == "benchmark":
                for issue in np.unique(d["issue"])[
                    :: max(1, len(np.unique(d["issue"])) // 3)
                ]:
                    take = d["issue"] == issue
                    labels = view.legacy.targets(int(issue))
                    for k in range(3):
                        j = d["asset"][take]
                        truth = np.where(
                            labels["horizon_valid"][j, k],
                            labels["returns"][j, k],
                            np.nan,
                        )
                        np.testing.assert_allclose(
                            d["targets"][take, k], truth, atol=0, rtol=0, equal_nan=True
                        )
        populations[pop] = {"sample_rows_all_folds": rowcount, **replay_controls(pop)}
    facts = pd.read_parquet(RUN / "qualified_facts.parquet")
    for field in ("filed_at", "period_start", "period_end"):
        assert not facts[field].dt.year.eq(2021).any()
    assert not facts.fiscal_year.eq(2021).any()
    raw = read_prices(
        PROJECT / "data/processed/prices/sp500_stocks.parquet", "2026-08-27"
    )
    bad = raw.close.gt(0) & (
        raw.high.lt(raw[["open", "close"]].max(axis=1))
        | raw.low.gt(raw[["open", "close"]].min(axis=1))
    )
    repairs = raw.loc[bad, ["date", "ticker"]].astype(str).to_dict("records")
    benchmark = View("benchmark")
    source_names = {
        ("GHC" if s == "WPO" else s): j for j, s in enumerate(benchmark.meta["tickers"])
    }
    original_quotes = pd.read_parquet(
        PROJECT
        / "data/raw/response_v2/wiki_archive/candidate_histories_2010_2018_audit_only.parquet",
        columns=["date", "ticker", "open", "high", "low", "close"],
        filters=[
            ("date", "<=", "2018-03-27"),
            ("ticker", "in", list(source_names)),
        ],
    )
    crossed = (
        original_quotes.high < original_quotes[["open", "close", "low"]].max(axis=1)
    ) | (original_quotes.low > original_quotes[["open", "close", "high"]].min(axis=1))
    original_repairs = []
    for row in original_quotes.loc[crossed].itertuples():
        date = str(row.date)[:10]
        included = date in benchmark.sessions
        if included:
            issue = int(np.flatnonzero(benchmark.sessions == date)[0])
            asset = source_names[row.ticker]
            assert np.isnan(benchmark.arrays["stock"][issue, asset, [2, 9, 11]]).all()
        original_repairs.append(
            {
                "date": date,
                "source_ticker": row.ticker,
                "present_in_new_view": included,
                "policy": "mask quote range, dollar volume and gap when present; preserve independent endpoint labels",
            }
        )
    # Recompute actual detector prefixes at unknown onsets; no checkpoint weights exist here.
    falsifier_replays = 0
    for world in (
        "stable",
        "correlation_shift",
        "nonlinear_environment_shift",
        "hidden_sector_change",
    ):
        with np.load(RUN / f"environment_{world}.npz", allow_pickle=False) as a:
            for k in (0, 255):
                x, y, onset = panel(141147000 + k, world)
                assert onset == a["onsets"][k]
                for name, columns in zip(READOUTS, (1, 2, 3), strict=True):
                    _, p = monitor(x, y, columns)
                    np.testing.assert_allclose(
                        p, a[name][k], atol=0, rtol=0, equal_nan=True
                    )
                    falsifier_replays += 1
    old = {}
    for name, args in (
        (
            "company_response_v3_1",
            ["code/research/seal_company_response_v3_1.py", "--verify"],
        ),
        ("response_persistence", ["-m", "response_persistence.seal", "--verify"]),
    ):
        result = subprocess.run(
            [sys.executable, "-B", *args],
            cwd=PROJECT,
            text=True,
            capture_output=True,
            check=True,
        )
        old[name] = json.loads(result.stdout)
        assert old[name]["status"] == "passed"
    tests = (RUN / "final_tests.log").read_text()
    assert "23 passed" in tests
    profile = load("compute_profile.json")
    assert (
        profile["profile_neural_updates"] == 600
        and profile["full_candidate_parents"] == 0
    )
    save(
        "verification.json",
        {
            "status": "passed",
            "populations": populations,
            "regression_tests": 23,
            "constructed_detector_replays": falsifier_replays,
            "old_seals": old,
            "raw_crossed_candles_masked_by_new_view": {
                "broad": repairs,
                "benchmark_source": original_repairs,
            },
            "qualified_fact_records": len(facts),
            "constructed_worlds_per_mechanism": 256,
            "constructed_mechanisms": len(WORLDS),
            "numeric_2021_used": False,
            "full_candidate_neural_fits": 0,
            "disposable_profile_updates": 600,
            "observables_control_version": "mask_filter_corrected_v2",
            "statistical_confirmation": False,
            "unexecuted_candidate_runner": "Plan validated; only its shared loss/encoder/batch computation was exercised in profiles and tests.",
        },
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "old_seals": "passed",
                "regression_tests": 23,
                "populations": populations,
            }
        )
    )


if __name__ == "__main__":
    main()
