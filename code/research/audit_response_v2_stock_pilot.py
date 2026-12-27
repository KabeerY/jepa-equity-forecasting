"""Read-only verification of source-pinned financial-pilot fits and saved scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    run = args.run.resolve()
    source = read(run / "source_snapshot_manifest.json")
    assert sha(run / "source_snapshot.tar.gz") == source["archive_sha256"]
    for item in source["files"]:
        assert sha(run / "source_snapshot" / item["file"]) == item["sha256"]
    sys.path.insert(0, str(run / "source_snapshot/code/modeling"))
    import numpy as np
    import pandas as pd
    import torch
    from worldline_models.response_v2.schema import digest
    from worldline_models.response_v2.stock_data import (
        HORIZONS,
        build_panel,
        compile_stock_cases,
    )
    from worldline_models.response_v2.stock_model import StockModel, stock_draws
    from worldline_models.response_v2.stock_run import baseline_draws
    from worldline_models.response_v2.training import source_hash

    torch.set_num_threads(1)
    assert source_hash() == source["code_hash"]
    result = read(run / "pilot_result.json")
    assert result["financial_fits"] == 18
    roster = read(
        root
        / "artifacts/research/response_v2/issuer_2026-11-12/frozen_formation_roster.json"
    )
    sources = read(
        root / "data/raw/response_v2/stock_pilot_2026-11-12/primary_sources.json"
    )
    prepared = {}
    score_files = 0
    score_rows = 0
    fits = []
    replays = []
    for lag in (0, 1):
        directory = run / ("lag_" + str(lag))
        protocol = read(directory / "protocol.json")
        panel = build_panel(root, protocol, roster, sources)
        cases = compile_stock_cases(panel, protocol)
        audit = read(directory / "data_audit.json")
        assert cases.content_hash() == audit["data_hash"]
        ledger = pd.read_parquet(directory / "eligibility.parquet")
        assert sha(directory / "eligibility.parquet") == audit["ledger_sha256"]
        assert len(panel.security_ids) == 32 and not any(
            d.startswith("2021") for d in panel.sessions
        )
        inputs_path = directory / "history_inputs.pkl"
        assert (
            sha(inputs_path)
            == read(directory / "history_inputs_manifest.json")["sha256"]
        )
        inputs = pickle.loads(inputs_path.read_bytes())
        assert not hasattr(inputs, "targets") and not hasattr(inputs, "future")
        for scores_path in sorted(directory.rglob("*_scores.parquet")):
            frame = pd.read_parquet(scores_path)
            assert (
                sha(scores_path)
                == read(scores_path.with_suffix(".sha256.json"))["sha256"]
            )
            keys = ["stage", "origin", "security_id", "horizon"]
            merged = frame[keys + ["supported"]].merge(
                ledger[keys + ["supported"]],
                on=keys,
                validate="one_to_one",
                suffixes=("_score", "_ledger"),
            )
            assert len(merged) == len(frame) and np.array_equal(
                merged.supported_score, merged.supported_ledger
            )
            expected = read(
                scores_path.with_name(
                    scores_path.name.replace("_scores.parquet", "_summary.json")
                )
            )
            use = frame.loc[frame.supported & frame.issuer_fold.eq("fit")]
            F = float(
                use.groupby(["horizon", "origin"])
                .normalized_crps.mean()
                .groupby("horizon")
                .mean()
                .mean()
            )
            assert abs(F - expected["F"]) < 1e-14
            score_files += 1
            score_rows += len(frame)
        for fit_path in sorted(directory.rglob("fit_result.json")):
            fit = read(fit_path)
            checkpoint = fit_path.with_name("last.pt")
            assert sha(checkpoint) == fit["checkpoint_sha256"]
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert (
                saved["contract_hash"]
                == digest(saved["contract"])
                == fit["contract_hash"]
            )
            assert saved["contract"]["code_hash"] == source_hash()
            assert saved["contract"]["data_hash"] == audit["data_hash"]
            assert (
                saved["step"]
                == saved["sampler_cursor"]
                == len(saved["records"])
                == 2000
            )
            assert saved["optimizer"]["state"] and set(saved["rng"]) == {
                "torch",
                "numpy",
                "python",
            }
            arm = fit["arm"]
            torch.manual_seed(fit["seed"])
            model = StockModel(arm)
            model.load_state_dict(saved["model"])
            model.eval()
            for stage in ("select", "score"):
                frame = pd.read_parquet(fit_path.parent / (stage + "_scores.parquet"))
                good = frame.loc[frame.supported]
                origin = sorted(good.origin.unique())[0 if stage == "select" else -1]
                t = panel.sessions.index(origin)
                draws, _ = stock_draws(model, inputs, t, lag)
                group = good.loc[good.origin.eq(origin)]
                error = 0.0
                for row in group.itertuples():
                    n = panel.security_ids.index(row.security_id)
                    j = HORIZONS.index(row.horizon)
                    x = draws[n, j]
                    expected_values = [
                        row.lower_80,
                        row.median_return,
                        row.upper_80,
                        row.sign_probability,
                    ]
                    values = [*np.quantile(x, [0.1, 0.5, 0.9]), (x > 0).mean()]
                    error = max(
                        error,
                        float(np.max(np.abs(np.asarray(values) - expected_values))),
                    )
                    assert row.target_return == cases.targets[t, n, j]
                assert error == 0.0
                replays.append(
                    {
                        "lag": lag,
                        "arm": arm,
                        "seed": fit["seed"],
                        "origin": origin,
                        "compared_asset_horizons": len(group),
                        "max_error": error,
                    }
                )
            fits.append(
                {
                    "arm": arm,
                    "seed": fit["seed"],
                    "lag": lag,
                    "checkpoint_sha256": sha(checkpoint),
                    "steps": saved["step"],
                    "calibration_status": fit["calibration"]["status"],
                }
            )
        prepared[lag] = (cases, inputs)
    cases, inputs = prepared[0]
    p = cases.panel
    manual = []
    for symbol, start, end, multiplier in [
        ("MA", "2014-01-21", "2014-01-22", 10),
        ("TMK", "2014-07-01", "2014-07-02", 1.5),
        ("V", "2015-03-18", "2015-03-19", 4),
    ]:
        n = p.symbols.index(symbol)
        t = p.sessions.index(start)
        u = p.sessions.index(end)
        expected = multiplier * p.prices[u, n, 3] / p.prices[t, n, 3] - 1
        assert abs(cases.targets[t, n, 0] - expected) < 1e-12
        manual.append(
            {
                "symbol": symbol,
                "origin": start,
                "horizon": 1,
                "expected_return": float(expected),
                "status": "pass",
            }
        )
    for symbol, start, terminal_value in [
        ("DTV", "2015-07-23", 28.5 + 1.892 * 34.29),
        ("PCP", "2016-01-28", 235.0),
    ]:
        n = p.symbols.index(symbol)
        t = p.sessions.index(start)
        expected = terminal_value / p.prices[t, n, 3] - 1
        np.testing.assert_allclose(cases.targets[t, n], expected, rtol=0, atol=1e-12)
        manual.append(
            {
                "symbol": symbol,
                "origin": start,
                "terminal_equivalent_capital": terminal_value,
                "all_three_horizon_returns": float(expected),
                "status": "pass",
            }
        )
    for symbol, day in [
        ("NOV", "2014-05-30"),
        ("WPO", "2015-06-30"),
        ("COST", "2017-05-05"),
    ]:
        n = p.symbols.index(symbol)
        t = p.sessions.index(day)
        assert np.isnan(cases.targets[t, n]).all()
        manual.append(
            {
                "symbol": symbol,
                "origin": day,
                "status": "correctly_masked_unresolved_action",
            }
        )
    n = p.symbols.index("WFC")
    t = p.sessions.index("2017-11-07")
    assert (
        np.isnan(cases.targets[t, n, 0]) and np.isfinite(cases.targets[t, n, 1:]).all()
    )
    assert not np.isfinite(cases.future[t, n]).all()
    expected = p.prices[t + 5, n, 3] / p.prices[t, n, 3] - 1
    assert abs(cases.targets[t, n, 1] - expected) < 1e-12
    manual.append(
        {
            "symbol": "WFC",
            "origin": "2017-11-07",
            "status": "missing_next_close_preserves_later_endpoints",
            "five_session_return": float(expected),
        }
    )
    selected = read(run / "selection.json")["selected"]
    replay_dir = run / "lag_0/named_replay"
    stored = np.load(replay_dir / "scenarios.npy", allow_pickle=False)
    receipt = read(replay_dir / "h1.json")
    t = p.sessions.index(receipt["origin"])
    if selected in ("DIRECT", "FIXED", "JEPA"):
        saved = torch.load(
            run / "lag_0" / selected / "seed_61111/last.pt",
            map_location="cpu",
            weights_only=False,
        )
        torch.manual_seed(61111)
        model = StockModel(selected)
        model.load_state_dict(saved["model"])
        model.eval()
        repeated, _ = stock_draws(model, inputs, t, 0)
    else:
        repeated = baseline_draws(
            selected, inputs, t, 0, read(run / "lag_0/ridge.json")
        )
    np.testing.assert_array_equal(stored, repeated)
    for h in HORIZONS:
        receipt = read(replay_dir / ("h" + str(h) + ".json"))
        assert receipt["receipt_id"] == digest(
            {k: v for k, v in receipt.items() if k != "receipt_id"}
        )
        assert receipt["scenario_sha256"] == sha(replay_dir / "scenarios.npy")
    report = {
        "status": "passed",
        "financial_fit_checkpoints": len(fits),
        "optimizer_updates": sum(x["steps"] for x in fits),
        "source_archive_sha256": source["archive_sha256"],
        "source_files_verified": len(source["files"]),
        "score_files_verified": score_files,
        "individual_score_rows_verified": score_rows,
        "checkpoints": fits,
        "selected_neural_forecast_replays": replays,
        "manual_action_and_gap_checks": manual,
        "named_replay": {
            "model": selected,
            "receipts": 3,
            "shape": list(stored.shape),
            "max_error": 0.0,
            "label_store_loaded": False,
        },
        "full_study_gate_passed": False,
        "all_forecasts_recomputed": False,
        "scope": "Retrospective early-period financial pilot; selected saved forecasts and all score hashes/support verified",
    }
    (run / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in (
                    "checkpoints",
                    "selected_neural_forecast_replays",
                    "manual_action_and_gap_checks",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
