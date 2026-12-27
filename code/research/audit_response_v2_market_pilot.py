"""Independent source, target, score, cutoff and historical joint-replay audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run, project = args.run.resolve(), args.project.resolve()
    frozen = read(run / "source_snapshot_manifest.json")
    assert sha(run / "source_snapshot.tar.gz") == frozen["archive_sha256"]
    for row in frozen["files"]:
        assert sha(run / "source_snapshot" / row["file"]) == row["sha256"]
    sys.path.insert(0, str(run / "source_snapshot/code/modeling"))
    import numpy as np
    import pandas as pd
    from worldline_models.response_v2.artifacts import write_json
    from worldline_models.response_v2.classical import classical_forecast
    from worldline_models.response_v2.evaluation import aggregate, score_panel
    from worldline_models.response_v2.experiment import initialize, reload_model
    from worldline_models.response_v2.forecasts import make_receipts, neural_forecast
    from worldline_models.response_v2.market_data import MarketCaseBook, prepare
    from worldline_models.response_v2.market_run import load_history_inputs
    from worldline_models.response_v2.objectives import query_weights
    from worldline_models.response_v2.schema import digest
    from worldline_models.response_v2.training import source_hash

    initialize(61111)
    assert source_hash() == frozen["code_hash"]
    protocol = read(run / "lag1/protocol.json")
    checkpoints, files, replays, target_checks, timing_checks = [], [], [], [], []
    joint_diagnostics, support_reports, source_reports = [], [], []
    compared_summaries = 0
    for lag in (1, 0):
        directory = run / f"lag{lag}"
        cases, outcomes, contract, _ = prepare(project, directory, lag)
        assert contract == read(directory / "data_contract.json")
        assert not any(d.startswith("2021") for d in cases.features.panel.sessions)
        assert len(cases.asset_ids) == 32 and cases.fit_assets.sum() == 30
        assert len(cases.transforms.fit_issuer_ids) == 30
        assert cases.transforms.fit_through == "2015-12-31"
        f, p = cases.features, cases.features.panel
        source = read(directory / "data_gate.json")
        source_reports.append(
            {
                "lag": lag,
                "audit_hash": digest(source),
                "etf_rows": source["etf_rows_loaded"],
            }
        )
        # Recompute each ETF factor directly from admitted raw closing prices.
        proxy_close = p.prices[:, -4:, 3]
        simple = proxy_close[1:] / proxy_close[:-1] - 1
        expected = np.column_stack(
            [simple[:, 0], simple[:, 1], simple[:, 2] - simple[:, 3]]
        )
        np.testing.assert_allclose(f.raw_factors[1:], expected, rtol=0, atol=1e-15)
        assert not np.isfinite(p.prices[..., 4]).any()
        assert not np.isfinite(p.prices[:, -4:, [0, 1, 2, 4]]).any()
        # Expected targets/maturity are built once, independently of every score file.
        targets = np.zeros((len(p.sessions), 32, 3))
        permitted = {}
        for stage in ("select", "calibrate", "score"):
            end = cases.clock.calendar.date_to_session(
                pd.Timestamp(protocol[stage][1]), direction="previous"
            )
            cutoff = pd.Timestamp(cases.clock.issue(end.strftime("%Y-%m-%d"))).value
            allowed = np.zeros((len(p.sessions), 32), dtype=bool)
            for t, day in enumerate(p.sessions):
                if not protocol[stage][0] <= day <= protocol[stage][1] or t < 1:
                    continue
                daily, _, valid, _, available = outcomes.packet(t)
                actual = np.cumprod(1 + daily, axis=-1) - 1
                targets[t] = actual[:, [0, 4, 19]]
                allowed[t] = (
                    valid
                    & cases.present(t)
                    & cases.present(t - 1)
                    & (available <= cutoff)
                )
                if cases.clock.shift(day, 21) > protocol[stage][1]:
                    allowed[t] = False
            permitted[stage] = allowed
        session_lookup = {s: t for t, s in enumerate(p.sessions)}
        name_lookup = {s: n for n, s in enumerate(cases.asset_ids)}
        scale = cases.transforms.scales_for(cases.asset_ids)
        reference = read(directory / "inputs/metric_reference.json")
        correlations = read(directory / "inputs/correlations.json")
        classical = read(directory / "classical/model.json")
        assert (
            digest({k: v for k, v in classical.items() if k != "model_hash"})
            == classical["model_hash"]
        )
        arm_frames = {}
        for arm in (*protocol["baselines"], *protocol["arms"]):
            seeds = (
                [61111]
                if arm in protocol["baselines"] or lag == 0
                else protocol["seeds"]
            )
            for seed in seeds:
                if arm in protocol["arms"]:
                    fitted = directory / arm / f"seed_{seed}"
                    result = read(fitted / "fit_result.json")
                    assert result["completed_steps"] == result["planned_steps"] == 2000
                    assert sha(fitted / "last.pt") == result["checkpoint_sha256"]
                    model, saved = reload_model(fitted / "last.pt", cases)
                    assert saved["contract"]["data"] == contract
                    assert digest(saved["contract"]) == saved["contract_hash"]
                    assert saved["contract"]["config"]["conditional_weight"] == 0.5
                    assert saved["contract"]["config"]["through"] == "2015-12-31"
                    assert all(
                        np.isfinite(v)
                        for record in saved["records"]
                        for k, v in record.items()
                        if isinstance(v, (int, float))
                    )
                    checkpoints.append(
                        {
                            "lag": lag,
                            "arm": arm,
                            "seed": seed,
                            "sha256": result["checkpoint_sha256"],
                            "updates": 2000,
                        }
                    )
                    evaluation = fitted / "evaluation"

                    def predict(t, lead, m=model, h=saved["contract_hash"]):
                        return neural_forecast(
                            m, cases, t, correlations, model_hash=h, lead=lead
                        )
                else:
                    evaluation = directory / "classical" / arm

                    def predict(t, lead, a=arm):
                        return classical_forecast(classical, a, cases, t, lead=lead)

                for stage in ("select", "calibrate", "score"):
                    scores = pd.read_parquet(evaluation / f"{stage}_scores.parquet")
                    joint = pd.read_parquet(evaluation / f"{stage}_joint.parquet")
                    for kind, frame in (("scores", scores), ("joint", joint)):
                        path = evaluation / f"{stage}_{kind}.parquet"
                        files.append(
                            {
                                "file": str(path.relative_to(run)),
                                "sha256": sha(path),
                                "rows": len(frame),
                            }
                        )
                    assert scores.seed.eq(seed).all() and scores.arm.eq(arm).all()
                    assert not scores.origin.str.startswith("2021").any()
                    t = scores.origin.map(session_lookup).to_numpy(int)
                    n = scores.security_id.map(name_lookup).to_numpy(int)
                    j = scores.horizon.map({1: 0, 5: 1, 20: 2}).to_numpy(int)
                    ok = scores.supported.to_numpy(bool)
                    assert permitted[stage][t[ok], n[ok]].all()
                    np.testing.assert_allclose(
                        scores.loc[ok, "target_return"],
                        targets[t[ok], n[ok], j[ok]],
                        rtol=0,
                        atol=0,
                    )
                    np.testing.assert_allclose(
                        scores.loc[ok, "normalized_crps"],
                        scores.loc[ok, "crps"] / scale[n[ok], j[ok]],
                        rtol=0,
                        atol=0,
                    )
                    if lag:
                        assert scores.equivalent_capital_mae.isna().all()
                    if stage == "score":
                        arm_frames[(arm, seed)] = (scores, joint)
                # Recreate selected historical panels, including the full 32-name joint law.
                scores, joint = arm_frames[(arm, seed)]
                for day in ("2017-01-03", "2017-08-01", "2018-01-03"):
                    for lead in (0, 1):
                        t = session_lookup[day]
                        forecast = predict(t, lead)
                        observed, queries = score_panel(
                            cases,
                            outcomes,
                            forecast,
                            reference,
                            through=protocol["score"][1],
                        )
                        old = scores.loc[scores.origin.eq(day) & scores.lead.eq(lead)]
                        new = pd.DataFrame(observed)
                        old = old.set_index(["security_id", "horizon"]).sort_index()
                        new = new.set_index(["security_id", "horizon"]).sort_index()
                        np.testing.assert_array_equal(old.supported, new.supported)
                        cols = [
                            "crps",
                            "normalized_crps",
                            "median_return",
                            "sign_probability",
                            "lower_80",
                            "upper_80",
                        ]
                        np.testing.assert_allclose(
                            old.loc[old.supported, cols],
                            new.loc[new.supported, cols],
                            rtol=0,
                            atol=0,
                        )
                        old_q = (
                            joint.loc[joint.origin.eq(day) & joint.lead.eq(lead)]
                            .set_index(["query_id", "horizon"])
                            .sort_index()
                        )
                        new_q = (
                            pd.DataFrame(queries)
                            .set_index(["query_id", "horizon"])
                            .sort_index()
                        )
                        np.testing.assert_array_equal(old_q.supported, new_q.supported)
                        np.testing.assert_allclose(
                            old_q.loc[old_q.supported, "crps"],
                            new_q.loc[new_q.supported, "crps"],
                            rtol=0,
                            atol=0,
                        )
                        compared_summaries += int(
                            old.supported.sum() + old_q.supported.sum()
                        )
                        replays.append(
                            {
                                "lag": lag,
                                "arm": arm,
                                "seed": seed,
                                "origin": day,
                                "lead": lead,
                            }
                        )
            # Matched score support and aggregation must agree with the reported card.
            matched = pd.read_parquet(
                directory / "comparison" / f"{arm}_matched_scores.parquet"
            )
            card = read(run / "scorecard.json")[str(lag)]["arms"][arm]
            for stage in ("select", "calibrate", "score"):
                assert aggregate(matched.loc[matched.stage.eq(stage)]) == {
                    k: v for k, v in card[stage].items() if k != "joint"
                }
        # Missing archive day: no 21-session target may cross it. Endpoints from
        # the older pilot deliberately had a different support rule.
        gap = session_lookup["2017-11-08"]
        assert not np.isfinite(p.prices[gap, :32, 3]).any()
        for t in range(gap - 21, gap + 1):
            assert not outcomes.packet(t)[2].any()
        for symbol, day, payoff in (
            ("DTV", "2015-07-23", 28.5 + 1.892 * 34.29),
            ("PCP", "2016-01-28", 235.0),
        ):
            symbols = [v["symbol"] for v in source["stocks"]["input_rows"]]
            n, t = symbols.index(symbol), session_lookup[day]
            realization, reason = p.realization(t, 21, n, cases.clock)
            assert reason is None
            assert abs(realization[0][-1] - (payoff / p.prices[t, n, 3] - 1)) < 1e-12
            assert not cases.present(t + 1)[n]
            target_checks.append(
                {
                    "lag": lag,
                    "symbol": symbol,
                    "original_share_terminal_capital": payoff,
                }
            )
        query = query_weights(tuple(np.asarray(cases.asset_ids)[cases.fit_assets]))
        for split, definitions in query.items():
            for definition in definitions:
                supported = next(iter(arm_frames.values()))[1]
                supported = supported.loc[supported.query_id.eq(definition["id"])]
                support_reports.append(
                    {
                        "lag": lag,
                        "split": split,
                        "query_id": definition["id"],
                        "weights": definition["weights"],
                        "unique_supported_dates": supported.loc[
                            supported.supported
                        ].origin.nunique(),
                        "candidate_dates": supported.origin.nunique(),
                    }
                )
        # A genuine serving replay loads only a bounded input prefix. Mutating
        # every not-yet-admitted value/missingness must leave its forecast fixed.
        history = load_history_inputs(directory, "2017-01-03")
        t = len(history.features.panel.sessions) - 1
        hf = history.features
        cutoff = hf.issue_times[t]
        x, c = hf.values.copy(), hf.context.copy()
        x[hf.available_at > cutoff] = np.nan
        c[hf.context_available_at > cutoff] = np.nan
        returns, factors = hf.raw_returns.copy(), hf.raw_factors.copy()
        returns[hf.available_at[..., 0] > cutoff] = 999
        factors[hf.context_available_at[:, :3] > cutoff] = 999
        changed = MarketCaseBook(
            replace(hf, values=x, context=c, raw_returns=returns, raw_factors=factors),
            history.transforms,
            history.fit_assets,
            formation=history.formation,
            active=history.active,
            source_lag=lag,
        )
        assert history.snapshot_hash(t) == changed.snapshot_hash(t)
        for arm in ("D0", "A0", "A3"):
            fitted = directory / arm / "seed_61111"
            model, saved = reload_model(fitted / "last.pt", history)
            a = neural_forecast(
                model, history, t, correlations, model_hash=saved["contract_hash"]
            )
            b = neural_forecast(
                model, changed, t, correlations, model_hash=saved["contract_hash"]
            )
            np.testing.assert_array_equal(a.paths, b.paths)
            timing_checks.append(
                {
                    "lag": lag,
                    "arm": arm,
                    "unadmitted_values_and_missingness_invariant": True,
                }
            )
        # Exact marginal-preserving cross-company scenario permutation. Joint
        # scores should respond; every single-company marginal is unchanged.
        forecast = a
        rng = np.random.default_rng(61112631)
        shuffled = forecast.paths.copy()
        for n in range(shuffled.shape[1]):
            shuffled[:, n] = shuffled[rng.permutation(len(shuffled)), n]
        original = replace(forecast, origin_index=session_lookup["2017-01-03"])
        permuted = replace(original, paths=shuffled)
        marginal_a, joint_a = score_panel(
            cases, outcomes, original, reference, through=protocol["score"][1]
        )
        marginal_b, joint_b = score_panel(
            cases, outcomes, permuted, reference, through=protocol["score"][1]
        )
        ma, mb = pd.DataFrame(marginal_a), pd.DataFrame(marginal_b)
        np.testing.assert_allclose(
            ma.loc[ma.supported, "crps"],
            mb.loc[mb.supported, "crps"],
            rtol=0,
            atol=1e-15,
        )
        ja, jb = pd.DataFrame(joint_a), pd.DataFrame(joint_b)
        delta = np.abs(
            ja.loc[ja.supported, "crps"].to_numpy()
            - jb.loc[jb.supported, "crps"].to_numpy()
        )
        assert len(delta) and delta.max() > 1e-8
        joint_diagnostics.append(
            {
                "lag": lag,
                "marginals_preserved": True,
                "joint_queries_changed": int((delta > 1e-8).sum()),
                "max_joint_crps_change": float(delta.max()),
                "scope": "one historical A3 panel; computation diagnostic, not a skill comparison",
            }
        )
    assert len(checkpoints) == 24 and sum(v["updates"] for v in checkpoints) == 48000
    # Reproduce the delivered selected model's scenario panel and receipts exactly.
    chosen = read(run / "selection.json")["selected"]
    history = load_history_inputs(run / "lag1", "2017-01-03")
    t = len(history.features.panel.sessions) - 1
    if chosen in protocol["arms"]:
        model, saved = reload_model(
            run / "lag1" / chosen / "seed_61111/last.pt", history
        )
        forecast = neural_forecast(
            model,
            history,
            t,
            read(run / "lag1/inputs/correlations.json"),
            model_hash=saved["contract_hash"],
        )
    else:
        forecast = classical_forecast(
            read(run / "lag1/classical/model.json"), chosen, history, t
        )
    manifest = read(run / "selected_replay/scenario_manifest.json")
    np.testing.assert_array_equal(
        np.load(run / "selected_replay" / manifest["file"]), forecast.paths
    )
    receipts = make_receipts(
        history,
        forecast,
        run / "audit_selected_replay",
        security_id=history.asset_ids[0],
    )
    for receipt in receipts:
        assert receipt == read(
            run / "selected_replay" / (receipt["receipt_id"] + ".json")
        )
        assert receipt["case"]["reference_price"] is None
    report = {
        "status": "passed",
        "source_code_hash": source_hash(),
        "source_archive_sha256": frozen["archive_sha256"],
        "checkpoints": checkpoints,
        "score_files": files,
        "score_rows_checked": sum(v["rows"] for v in files),
        "replayed_forecasts": len(replays),
        "replayed_supported_summaries": compared_summaries,
        "replays": replays,
        "terminal_checks": target_checks,
        "cutoff_invariance": timing_checks,
        "joint_diagnostics": joint_diagnostics,
        "source_reports": source_reports,
        "selected_receipts_replayed": len(receipts),
        "later_period_gate_passed": False,
    }
    write_json(run / "verification.json", report, immutable=True)
    write_json(run / "joint_support.json", support_reports, immutable=True)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("checkpoints", "score_files", "replays", "source_reports")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
