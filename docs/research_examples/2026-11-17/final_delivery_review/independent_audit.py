"""Read-only checks of the sealed release; writes only this review directory."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.special import stdtrit

ROOT = Path(__file__).resolve().parents[4]
BUILD = ROOT / "artifacts/research/worldline_final_build_2026-11-17_v1"
M6 = ROOT / "artifacts/research/worldline_final_m6_v2_2026-11-17_v1"
OUT = Path(__file__).parent
DELIVERY = BUILD / "delivery"
sys.dont_write_bytecode = True
sys.path.insert(0, str(DELIVERY / "models/serving_market_jepa/app"))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(name, value):
    path = OUT / name
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def archive():
    manifest = read(BUILD / "FINAL_MANIFEST.json")
    mismatches = [
        name
        for name, expected in manifest["files"].items()
        if sha(ROOT / name) != expected
    ]
    assert not mismatches, mismatches
    complete = read(BUILD / "COMPLETE.json")
    assert complete["final_manifest_sha256"] == sha(BUILD / "FINAL_MANIFEST.json")
    return {
        "verified_files": len(manifest["files"]),
        "mismatches": mismatches,
        "completion_binds_manifest": True,
        "manifest_sha256": sha(BUILD / "FINAL_MANIFEST.json"),
    }


def oracle():
    from worldline_final_build.changepoint import Profile, response_evidence

    bank = read(M6 / "query_bank.json")
    q = np.asarray(bank["queries"])
    scale = 0.012
    old = Profile(
        np.zeros((8, 10)),
        np.tile(np.eye(10)[None] * 1e-16, (8, 1, 1)),
        np.full(8, np.log(scale)),
        np.full(8, 1e-14),
        np.ones(8),
        np.full(8, 1e6),
        np.ones(8, bool),
    )
    cases = {
        "stable": ([], 1, 0.0),
        "issuer_slope": ([0], 1, 0.0045),
        "issuer_slope_negative": ([0], 1, -0.0045),
        "issuer_slope_100_times": ([0], 1, 0.45),
        "sector_slope": ([0, 1, 2], 1, 0.0045),
        "common_slope": (list(range(8)), 1, 0.0045),
        "intercept": ([0], 0, 0.0045),
    }
    records = {}
    for name, (issuers, coordinate, effect) in cases.items():
        mean = old.mean.copy()
        mean[issuers, coordinate] = effect
        evidence = response_evidence(replace(old, mean=mean), old, q, scale)
        curve = np.asarray(evidence["response_curve_specific"])
        se = np.asarray(evidence["response_curve_standard_error"])
        # A mathematical construct check only. Simultaneous pointwise bounds
        # imply a lower bound on the global RMS without independence of queries.
        # Real coverage still requires valid marginal uncertainty and calibration.
        critical = stdtrit(1e6 - 1, 1 - 0.01 / (2 * len(q)))
        rms_lower = float(
            np.sqrt(np.mean(np.maximum(np.abs(curve) - critical * se, 0.0) ** 2))
        )
        records[name] = {
            "old_response_score": float(evidence["score"][0]),
            "old_alert_at_099": bool(evidence["score"][0] >= 0.99),
            "global_rms": evidence["response_rms"],
            "minimum_rms": 0.1 * scale,
            "support_fraction": evidence["query_support_fraction"],
            "zero_effect_queries": int((np.abs(curve) < 1e-12).sum()),
            "queries_below_pointwise_effect": int((np.abs(curve) < 0.1 * scale).sum()),
            "construct_global_rms_lower": rms_lower,
            "construct_global_effect_detected": bool(rms_lower > 0.1 * scale),
        }
    assert not records["issuer_slope"]["old_alert_at_099"]
    assert not records["issuer_slope_100_times"]["old_alert_at_099"]
    for name in (
        "issuer_slope",
        "issuer_slope_negative",
        "issuer_slope_100_times",
        "sector_slope",
        "intercept",
    ):
        assert records[name]["construct_global_effect_detected"]
    for name in ("stable", "common_slope"):
        assert not records[name]["construct_global_effect_detected"]
    np.testing.assert_allclose(
        records["issuer_slope"]["old_response_score"],
        records["issuer_slope_negative"]["old_response_score"],
    )
    return {
        "scope": "analytic known-coefficient diagnostic, not a qualified replacement monitor",
        "query_bank_sha256": sha(M6 / "query_bank.json"),
        "queries": len(q),
        "old_selected_thresholds": read(M6 / "CALIBRATION_SELECTION.json")[
            "thresholds"
        ],
        "pure_first_slope_oracle_score_ceiling": float((q[:, 0] != 0).mean()),
        "records": records,
        "neural_updates": 0,
        "replacement_financial_power_measured": False,
    }


def primary_source():
    source = ROOT / "artifacts/research/worldline_final_source_2026-11-16_v1"
    meta = read(source / "manifest.json")
    context = np.load(source / "context.npy", mmap_mode="r")
    primary_path = BUILD / "refresh/VIX3M_primary.csv"
    primary = pd.read_csv(primary_path, dtype=str, keep_default_na=False)
    primary["DATE"] = pd.to_datetime(primary["DATE"])
    primary = primary.loc[primary["DATE"].dt.year != 2021].copy()
    primary["CLOSE"] = pd.to_numeric(primary["CLOSE"], errors="raise")
    series = primary.set_index("DATE")["CLOSE"]
    dates = pd.to_datetime(meta["sessions"])
    given = series.reindex(dates).to_numpy(float)
    reconstructed = np.exp(context[:, 6].astype(float) + context[:, 7].astype(float))
    valid = np.isfinite(reconstructed) & np.isfinite(given) & (given > 0)
    relative = np.abs(reconstructed[valid] / given[valid] - 1)
    assert (relative <= 0.01).all()
    tail = series.loc[series.index > dates[-1]]
    return {
        "source": "saved official CBOE VIX3M history, not newly fetched",
        "source_sha256": sha(primary_path),
        "historical_overlap": int(valid.sum()),
        "first_overlap": str(dates[valid][0].date()),
        "last_overlap": str(dates[valid][-1].date()),
        "maximum_relative_difference": float(relative.max()),
        "all_within_existing_one_percent_rule": True,
        "old_snapshot_end": str(dates[-1].date()),
        "newer_primary_rows": len(tail),
        "last_primary_date": str(series.index[-1].date()),
        "last_primary_value": float(series.iloc[-1]),
        "production_data_changed": False,
        "independent_raw_reserve_read": False,
    }


class NoFutureReads:
    def __init__(self, value, cutoff):
        self.value, self.cutoff = value, cutoff

    def __getitem__(self, key):
        first = key[0] if isinstance(key, tuple) else key
        if isinstance(first, slice):
            assert first.stop is not None and first.stop <= self.cutoff + 1
        else:
            assert np.max(first) <= self.cutoff
        return self.value[key]


def runtime_and_clocks():
    from worldline_final_build.inference import Forecaster
    from worldline_final_build.service import create_app
    from fastapi.testclient import TestClient

    replays, clocks, serving = [], [], {}
    for name in ("annual_2024", "annual_2025", "annual_2026", "serving"):
        fold = BUILD / "folds" / name
        plan = read(fold / "plan.json")
        for kind in ("MARKET_JEPA", "PCA_RIDGE"):
            folder = (
                DELIVERY / "models" if name == "serving" else BUILD / "bundles"
            ) / (name + "_" + kind.lower())
            model = Forecaster(
                folder, verify=False
            )  # Full independent release hashes checked first.
            data_name = "calibrate" if name == "serving" else "development"
            issue = np.load(fold / "data" / data_name / "issue.npy")
            asset = np.load(fold / "data" / data_name / "asset.npy")
            errors = []
            with np.load(
                fold / "assessment" / kind / (data_name + "_predictions.npz")
            ) as expected:
                for row in (7, len(issue) // 3, 2 * len(issue) // 3, len(issue) - 8):
                    params, _ = model._parameters(
                        int(issue[row]), np.array([asset[row]]), None
                    )
                    for key, value in zip(
                        ("weights", "location", "scale"), params, strict=True
                    ):
                        np.testing.assert_allclose(
                            value[0], expected[key][row], rtol=2e-5, atol=2e-7
                        )
                        errors.append(
                            float(np.abs(value[0] - expected[key][row]).max())
                        )
            replays.append(
                {
                    "model_id": model.meta["model_id"],
                    "sampled_issues": 4,
                    "max_absolute_parameter_difference": max(errors),
                }
            )
            if name == "serving":
                serving[kind] = model
            if kind == "PCA_RIDGE":
                continue
            source = model.source
            assert not np.char.startswith(source.sessions, "2021").any()
            fitted = set(model.normal["fit_ciks"])
            lawful = set(source.ciks[source.roles == "fit"])
            if not plan["all_issuers_fit"]:
                assert fitted.issubset(lawful)
            total_labels = 0
            for role in ("fit", "calibrate", "development"):
                d = fold / "data" / role
                if not d.exists():
                    continue
                ids = np.load(d / "issue.npy")
                masks = np.load(d / "target_mask.npy")
                assert (ids >= 251).all()
                assert (source.segment[ids] == source.segment[ids - 251]).all()
                cutoff = (
                    plan.get("calibration_maturity_end", plan[role][1])
                    if role == "calibrate"
                    else plan[role][1]
                )
                for j, h in enumerate((1, 5, 20)):
                    admitted = ids[masks[:, j]]
                    assert (source.sessions[admitted + h] <= cutoff).all()
                    assert (
                        source.segment[admitted + h] == source.segment[admitted]
                    ).all()
                    total_labels += len(admitted)
            clocks.append(
                {
                    "fold": name,
                    "mature_labels_checked": total_labels,
                    "normalizer_fit_issuers": len(fitted),
                    "all_issuers_fit": plan["all_issuers_fit"],
                    "reserved_session_or_history_crossing": False,
                }
            )

    parity, counts, guard = {}, {}, {}
    for kind, model in serving.items():
        one = model.predict_one("WFC")
        panel = {v["ticker"]: v for v in model.predict_all()}
        differences = []
        for a, b in zip(
            one["marginal_forecasts"], panel["WFC"]["marginal_forecasts"], strict=True
        ):
            for form in ("raw", "calibrated"):
                for key in a[form]:
                    np.testing.assert_allclose(
                        a[form][key], b[form][key], atol=2e-5, rtol=2e-5
                    )
                    differences.append(abs(a[form][key] - b[form][key]))
        parity[kind] = max(differences)
        counts[kind] = {
            "supported": sum(
                x["status"] == "forecast_available" for x in panel.values()
            ),
            "unsupported": {
                k: x["reason"]
                for k, x in panel.items()
                if x["status"] != "forecast_available"
            },
        }
        dated = model.predict_one("WFC", "2026-05-01")
        assert all("calibrated" not in f for f in dated["marginal_forecasts"])
        # Actually deny future-index reads during an historical prediction.
        t = model.source.issue_index("2026-05-01")
        arrays, prior = model.source.arrays, model.source.prior
        try:
            model.source.arrays = {k: NoFutureReads(v, t) for k, v in arrays.items()}
            model.source.prior = NoFutureReads(prior, t)
            assert model.predict_one("WFC", "2026-05-01") == dated
        finally:
            model.source.arrays, model.source.prior = arrays, prior
        guard[kind] = {
            "input_only_replay_under_future_index_denial": True,
            "future_calibrator_not_used_for_may_issue": True,
        }
    registry = read(DELIVERY / "registry.json")
    with TestClient(create_app(DELIVERY / "registry.json")) as client:
        assert client.get("/health").json()["training_on_request"] is False
        assert len(client.get("/models").json()) == 2
        mid = registry["aliases"]["jepa"]
        payload = {"model_id": mid, "ticker": "WFC"}
        assert client.post("/predict-one", json=payload).status_code == 200
        assert client.post("/predict-one", json={"ticker": "WFC"}).status_code == 400
        assert (
            client.post(
                "/predict-one", json={**payload, "as_of": "2026-11-17"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/predict-one",
                json={
                    **payload,
                    "scenario": {"horizon_sessions": 1, "standardized_query": [0] * 6},
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/predict-one",
                json={
                    **payload,
                    "scenario": {
                        "horizon_sessions": 20,
                        "standardized_query": [100] * 6,
                    },
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/predict-one",
                json={
                    **payload,
                    "scenario": {"horizon_sessions": 20, "standardized_query": [0] * 6},
                },
            ).status_code
            == 200
        )
    with tempfile.TemporaryDirectory() as cwd:
        output = Path(cwd) / "prediction.json"
        subprocess.run(
            [
                str(ROOT / ".venv/bin/python"),
                "-I",
                str(DELIVERY / "predict.py"),
                "--model",
                "jepa",
                "--ticker",
                "WFC",
                "--output",
                str(output),
            ],
            cwd=cwd,
            check=True,
            timeout=90,
        )
        assert read(output)[0] == serving["MARKET_JEPA"].predict_one("WFC")
    return {
        "model_parameter_replays": replays,
        "clocks": clocks,
        "eligible": counts,
        "one_all_max_numerical_difference": parity,
        "input_and_calibration_guards": guard,
        "isolated_CLI": True,
        "HTTP_clock_model_scenario_checks": True,
        "M6_full_suite_rerun": False,
        "training_updates": 0,
    }


def main():
    start = time.monotonic()
    result = {"archive": archive()}
    print("Independent archive verification passed", flush=True)
    result["m6_oracle"] = oracle()
    result["primary_vix3m"] = primary_source()
    print("M6 construct and primary-source checks complete", flush=True)
    result["runtime"] = runtime_and_clocks()
    result["seconds"] = time.monotonic() - start
    result["scope"] = (
        "Independent sampled replay, full archived hashes/maturity masks, not a new full training replication"
    )
    result["source_read_correction"] = (
        "AUDIT_READ_ORDER_CORRECTION.json; initial full-CSV numeric read preserved and disclosed"
    )
    write("independent_audit.json", result)
    print("All independent checks completed; release files unchanged", flush=True)


if __name__ == "__main__":
    main()
