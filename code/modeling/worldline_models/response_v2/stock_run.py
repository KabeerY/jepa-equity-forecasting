"""Deliver the authorized early-period financial pilot locally, through replay."""

from __future__ import annotations

import argparse
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .artifacts import write_bytes, write_json
from .calibration import apply_display_calibration, fit_display_calibration
from .formation import freeze_formation
from .metrics import ensemble_crps
from .schema import digest
from .stock_data import HORIZONS, build_panel, compile_stock_cases, file_hash
from .stock_model import ARMS, StockModel, fit_stock, stock_draws
from .training import source_hash


def frame_write(path, frame):
    stream = io.BytesIO()
    frame.to_parquet(stream, index=False)
    write_bytes(path, stream.getvalue())


def summary(frame):
    result = {
        "candidate_cases": len(frame),
        "supported_cases": int(frame.supported.sum()),
        "groups": [],
    }
    supported = frame.loc[frame.supported]
    metrics = [
        x
        for x in [
            "normalized_crps",
            "crps",
            "fair_crps",
            "median_mae",
            "no_change_mae",
            "squared_mean_error",
            "sign_brier",
            "base_sign_brier",
            "sign_accuracy",
            "coverage_50",
            "width_50",
            "coverage_80",
            "width_80",
            "floor_probability",
            "equivalent_capital_mae",
        ]
        if x in frame
    ]
    for (h, fold), g in supported.groupby(["horizon", "issuer_fold"]):
        values = g.groupby("origin")[metrics].mean().mean().to_dict()
        values = {k: float(v) for k, v in values.items() if np.isfinite(v)}
        values["return_rmse"] = values.pop("squared_mean_error") ** 0.5
        result["groups"].append(
            {
                "horizon": int(h),
                "issuer_fold": fold,
                "dates": g.origin.nunique(),
                "cases": len(g),
                **values,
            }
        )
    g = supported.loc[supported.issuer_fold == "fit"]
    result["F"] = (
        float(
            g.groupby(["horizon", "origin"]).normalized_crps.mean().groupby("horizon").mean().mean()
        )
        if len(g)
        else None
    )
    result["by_issuer"] = [
        {
            "security_id": name,
            "horizon": int(h),
            "cases": len(g),
            "dates": g.origin.nunique(),
            "normalized_crps": float(g.normalized_crps.mean()),
        }
        for (name, h), g in supported.groupby(["security_id", "horizon"])
    ]
    return result


def prepare(project, output, protocol):
    roster_path = (
        project / "artifacts/research/response_v2/issuer_2026-11-12/frozen_formation_roster.json"
    )
    roster = freeze_formation(project, roster_path)
    sources = json.loads(
        (project / "data/raw/response_v2/stock_pilot_2026-11-12/primary_sources.json").read_text()
    )
    panel = build_panel(project, protocol, roster, sources)
    cases = compile_stock_cases(panel, protocol)
    data_hash = cases.content_hash()
    write_json(output / "protocol.json", protocol, immutable=True)
    write_json(output / "sources.json", panel.source_contract, immutable=True)
    write_json(output / "transforms.json", cases.transforms, immutable=True)
    rows = []
    for stage, span in [
        ("fit", [protocol["formation"], protocol["fit_through"]]),
        *[(k, protocol[k]) for k in ("select", "calibrate", "score")],
    ]:
        for t, day in enumerate(panel.sessions):
            if not span[0] <= day <= span[1]:
                continue
            present = cases.input_present(t, protocol["bar_lag_sessions"])
            valid = cases.valid_targets(t, span[1])
            for n, symbol in enumerate(panel.symbols):
                for j, h in enumerate(HORIZONS):
                    reason = str(cases.reasons[t, n, j])
                    if not panel.active[t, n]:
                        reason = "original_security_exited"
                    elif not present[n]:
                        reason = "fewer_than_63_admitted_past_returns"
                    elif np.isfinite(cases.targets[t, n, j]) and not valid[n, j]:
                        reason = "unmatured_by_split_boundary"
                    supported = bool(present[n] and valid[n, j])
                    rows.append(
                        {
                            "stage": stage,
                            "origin": day,
                            "security_id": panel.security_ids[n],
                            "symbol": symbol,
                            "issuer_fold": "fit" if panel.fit_names[n] else "heldout",
                            "horizon": h,
                            "active_at_issue": bool(panel.active[t, n]),
                            "input_supported": bool(present[n]),
                            "supported": supported,
                            "reason": "supported" if supported else reason,
                            "auxiliary_complete": bool(
                                np.isfinite(cases.future[t, n]).all()
                                and t + 20 + protocol["bar_lag_sessions"] < len(panel.sessions)
                                and panel.sessions[
                                    min(
                                        t + 20 + protocol["bar_lag_sessions"],
                                        len(panel.sessions) - 1,
                                    )
                                ]
                                <= span[1]
                            ),
                        }
                    )
    ledger = pd.DataFrame(rows)
    frame_write(output / "eligibility.parquet", ledger)
    counts = (
        ledger.groupby(["stage", "symbol", "issuer_fold", "horizon"], dropna=False)
        .agg(
            candidate=("supported", "size"),
            supported=("supported", "sum"),
            active=("active_at_issue", "sum"),
            input_supported=("input_supported", "sum"),
            auxiliary_complete=("auxiliary_complete", "sum"),
        )
        .reset_index()
    )
    frame_write(output / "eligibility_by_issuer.parquet", counts)
    missing = ledger.loc[~ledger.supported].groupby(["stage", "reason"]).size()
    audit = {
        "evidence": "retrospective_financial_pilot",
        "data_hash": data_hash,
        "roster_hash": roster["roster_hash"],
        "roster_names": 32,
        "fit_issuers": int(panel.fit_names.sum()),
        "heldout_issuers": [
            i for i, ok in zip(panel.issuer_ids, panel.fit_names, strict=True) if not ok
        ],
        "ledger_sha256": file_hash(output / "eligibility.parquet"),
        "support": {
            stage: {
                "candidate_asset_horizons": len(g),
                "supported": int(g.supported.sum()),
                "active": int(g.active_at_issue.sum()),
                "dates": int(g.origin.nunique()),
            }
            for stage, g in ledger.groupby("stage")
        },
        "missing_by_stage_reason": [
            {"stage": s, "reason": r, "cases": int(v)} for (s, r), v in missing.items()
        ],
        "sensitivity_boundary": (
            "No finite universal bound for unresolved terminal/child payoffs is asserted. "
            "Scores are conditional on verified endpoints; event and exit exclusions remain "
            "in denominators. Headline full-cohort or later-regime claims remain unsupported"
        ),
        "reserved_2021_used": False,
        "full_study_gate_passed": False,
    }
    write_json(output / "data_audit.json", audit, immutable=True)
    # A serving bundle contains historical inputs and fitted transforms, no label book.
    inputs_path = output / "history_inputs.pkl"
    if not inputs_path.exists():
        write_bytes(inputs_path, pickle.dumps(cases.input_view(), protocol=5))
    write_json(
        output / "history_inputs_manifest.json",
        {"sha256": file_hash(inputs_path), "data_hash": data_hash},
        immutable=True,
    )
    return cases, audit


def ridge_fit(cases, lag):
    design, targets, weights = (
        [[] for _ in HORIZONS],
        [[] for _ in HORIZONS],
        [[] for _ in HORIZONS],
    )
    unit = np.asarray(cases.transforms["target_scales"])
    for t, day in enumerate(cases.panel.sessions):
        if not cases.protocol["formation"] <= day <= cases.protocol["fit_through"]:
            continue
        valid = cases.valid_targets(t, cases.protocol["fit_through"])
        names = np.flatnonzero(cases.panel.fit_names & cases.input_present(t, lag))
        if not len(names):
            continue
        values, mask, _ = cases.history(t, names, lag)
        x = np.column_stack([np.ones(len(names)), values[:, -1], mask[:, -1]])
        for j, _ in enumerate(HORIZONS):
            use = valid[names, j]
            if use.any():
                design[j].append(x[use])
                targets[j].extend(cases.targets[t, names[use], j] / unit[names[use], j])
                weights[j].extend([1 / use.sum()] * use.sum())
    result = {"through": cases.protocol["fit_through"], "lag": lag, "horizons": []}
    for xs, y, w in zip(design, targets, weights, strict=True):
        x = np.concatenate(xs)
        y = np.asarray(y)
        w = np.asarray(w)
        penalty = np.eye(x.shape[1]) * 4
        penalty[0, 0] = 0
        coefficient = np.linalg.solve(x.T @ (w[:, None] * x) + penalty, x.T @ (w * y))
        residual = y - x @ coefficient
        result["horizons"].append(
            {
                "coefficient": coefficient.tolist(),
                "residual_scale": max(float(np.sqrt(np.average(residual**2, weights=w))), 0.05),
                "fit_rows": len(y),
            }
        )
    result["hash"] = digest(result)
    return result


def baseline_draws(kind, cases, t, lag, ridge):
    names = np.arange(len(cases.panel.symbols))
    units = np.asarray(cases.transforms["target_scales"])
    draws = np.zeros((len(names), 3, 512))
    rng = np.random.default_rng([61112531, t, 61112541])
    if kind == "NO_CHANGE":
        return draws
    if kind == "RIDGE":
        values, mask, _ = cases.history(t, names, lag)
        x = np.column_stack([np.ones(len(names)), values[:, -1], mask[:, -1]])
        noise = rng.standard_t(7, draws.shape) * np.sqrt(5 / 7)
        for j, item in enumerate(ridge["horizons"]):
            draws[:, j] = (x @ np.asarray(item["coefficient"]))[:, None] + item[
                "residual_scale"
            ] * noise[:, j]
        return np.maximum(draws * units[..., None], -1)
    issue = t - lag
    for n in names:
        past = cases.daily_returns[max(0, issue - 125) : issue + 1, n]
        good = np.isfinite(past)
        past = past[good]
        if not len(past):
            continue
        age = np.arange(len(good) - 1, -1, -1)[good]
        weight = np.exp(-np.log(2) * age / 20)
        weight /= weight.sum()
        samples = rng.choice(past, (512, 20), p=weight)
        cumulative = np.cumprod(1 + samples, -1) - 1
        draws[n] = cumulative[:, np.asarray(HORIZONS) - 1].T
    return draws


def evaluate(cases, directory, kind, seed, lag, predict):
    rows = []
    units = np.asarray(cases.transforms["target_scales"])
    for stage in ("select", "calibrate", "score"):
        span = cases.protocol[stage]
        path = directory / (stage + "_scores.parquet")
        if path.exists():
            scores = pd.read_parquet(path)
            saved = json.loads(path.with_suffix(".sha256.json").read_text())
            if file_hash(path) != saved["sha256"]:
                raise ValueError("Saved financial scores changed")
            rows.append(scores)
            continue
        records = []
        for t, day in enumerate(cases.panel.sessions):
            if not span[0] <= day <= span[1]:
                continue
            present = cases.input_present(t, lag)
            valid = cases.valid_targets(t, span[1]) & present[:, None]
            if valid.any():
                draws = predict(t)
            for n, symbol in enumerate(cases.panel.symbols):
                for j, h in enumerate(HORIZONS):
                    row = {
                        "stage": stage,
                        "origin": day,
                        "security_id": cases.panel.security_ids[n],
                        "issuer_id": cases.panel.issuer_ids[n],
                        "symbol": symbol,
                        "horizon": h,
                        "issuer_fold": "fit" if cases.panel.fit_names[n] else "heldout",
                        "lead": 0,
                        "arm": kind,
                        "seed": seed,
                        "lag": lag,
                        "supported": bool(valid[n, j]),
                    }
                    if valid[n, j]:
                        x = draws[n, j]
                        y = cases.targets[t, n, j]
                        lo, q25, median, q75, hi = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
                        probability = float((x > 0).mean())
                        crps = float(ensemble_crps(x, y))
                        reference = cases.panel.prices[t, n, 3]
                        row.update(
                            target_return=float(y),
                            median_return=float(median),
                            lower_80=float(lo),
                            upper_80=float(hi),
                            sign_probability=probability,
                            positive_outcome=bool(y > 0),
                            crps=crps,
                            fair_crps=float(ensemble_crps(x, y, fair=True)),
                            normalized_crps=crps / units[n, j],
                            median_mae=float(abs(median - y)),
                            no_change_mae=float(abs(y)),
                            squared_mean_error=float((x.mean() - y) ** 2),
                            sign_brier=float((probability - (y > 0)) ** 2),
                            base_sign_brier=float(
                                (cases.transforms["sign_base_rate"][j] - (y > 0)) ** 2
                            ),
                            sign_accuracy=float((median > 0) == (y > 0)),
                            coverage_50=float(q25 <= y <= q75),
                            width_50=float(q75 - q25),
                            coverage_80=float(lo <= y <= hi),
                            width_80=float(hi - lo),
                            floor_probability=float((x == -1).mean()),
                            equivalent_capital_mae=None
                            if lag
                            else float(reference * abs(median - y)),
                        )
                    else:
                        row["unavailable_reason"] = (
                            str(cases.reasons[t, n, j])
                            if not np.isfinite(cases.targets[t, n, j])
                            else (
                                "input_history" if not present[n] else "unmatured_by_split_boundary"
                            )
                        )
                    records.append(row)
        scores = pd.DataFrame(records)
        frame_write(path, scores)
        write_json(path.with_suffix(".sha256.json"), {"sha256": file_hash(path)}, immutable=True)
        write_json(directory / (stage + "_summary.json"), summary(scores), immutable=True)
        rows.append(scores)
    return pd.concat(rows, ignore_index=True)


def paired(first, second, sessions, block, horizon):
    keys = ["origin", "security_id", "horizon", "seed"]
    a = first.loc[first.supported & first.issuer_fold.eq("fit") & first.horizon.eq(horizon)]
    b = second.loc[second.supported & second.issuer_fold.eq("fit") & second.horizon.eq(horizon)]
    joined = a[keys + ["normalized_crps"]].merge(
        b[keys + ["normalized_crps"]], on=keys, suffixes=("_a", "_b"), validate="one_to_one"
    )
    joined["delta"] = joined.normalized_crps_a - joined.normalized_crps_b
    per_date = joined.groupby(["origin", "security_id"]).delta.mean().groupby("origin").mean()
    dates = [d for d in sessions if first.origin.min() <= d <= first.origin.max()]
    values = per_date.reindex(dates).to_numpy()
    n = len(values)
    if n < block:
        return {"status": "insufficient_calendar_span", "block": block}
    rng = np.random.default_rng([61112561, block, horizon])
    replicates = []
    for _ in range(20):
        starts = rng.integers(0, n, (500, int(np.ceil(n / block))))
        indexes = ((starts[..., None] + np.arange(block)) % n).reshape(500, -1)[:, :n]
        replicates.extend(np.nanmean(values[indexes], axis=1).tolist())
    return {
        "status": "exploratory_paired_calendar_block_interval",
        "block": block,
        "dates": len(per_date),
        "difference_first_minus_second": float(np.nanmean(values)),
        "interval_95": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "resamples": 10000,
        "seeds_averaged_before_resampling": True,
        "scope": "One historical panel; dependence and retrospective development limits remain",
    }


def replay(output, model_dir, cases, kind, ridge):
    inputs_path = output / "history_inputs.pkl"
    manifest = json.loads((output / "history_inputs_manifest.json").read_text())
    if file_hash(inputs_path) != manifest["sha256"]:
        raise ValueError("Replay inputs changed")
    inputs = pickle.loads(inputs_path.read_bytes())
    assert not hasattr(inputs, "targets") and not hasattr(inputs, "future")
    if kind in ARMS:
        saved = torch.load(model_dir / "last.pt", map_location="cpu", weights_only=False)
        if saved["contract"]["code_hash"] != source_hash() or saved["contract_hash"] != digest(
            saved["contract"]
        ):
            raise ValueError("Replay computation differs")
        torch.manual_seed(saved["contract"]["seed"])
        model = StockModel(kind)
        model.load_state_dict(saved["model"])
        model.eval()

        def predict(t):
            return stock_draws(model, inputs, t, 0)[0]
    else:

        def predict(t):
            return baseline_draws(kind, inputs, t, 0, ridge)

    for t, day in enumerate(cases.panel.sessions):
        if (
            day >= cases.protocol["score"][0]
            and cases.input_present(t)[0]
            and np.isfinite(cases.targets[t, 0]).all()
        ):
            break
    first = predict(t)
    second = predict(t)
    np.testing.assert_array_equal(first, second)
    stream = io.BytesIO()
    np.save(stream, first, allow_pickle=False)
    write_bytes(output / "named_replay/scenarios.npy", stream.getvalue())
    receipts = []
    for j, h in enumerate(HORIZONS):
        x = first[0, j]
        lo, median, hi = np.quantile(x, [0.1, 0.5, 0.9])
        receipt = {
            "security_id": cases.panel.security_ids[0],
            "symbol": cases.panel.symbols[0],
            "origin": day,
            "issue_at": __import__("datetime")
            .datetime.fromisoformat(day + "T18:00:00")
            .replace(tzinfo=__import__("zoneinfo").ZoneInfo("America/New_York"))
            .isoformat(),
            "horizon": h,
            "target_end": cases.panel.sessions[t + h],
            "model": kind,
            "median_return": float(median),
            "lower_80": float(lo),
            "upper_80": float(hi),
            "positive_probability": float((x > 0).mean()),
            "data_hash": manifest["data_hash"],
            "scenario_sha256": file_hash(output / "named_replay/scenarios.npy"),
            "retrospective": True,
            "prospectively_issued": False,
        }
        receipt["receipt_id"] = digest(receipt)
        receipts.append(receipt)
        write_json(output / "named_replay" / ("h" + str(h) + ".json"), receipt, immutable=True)
    write_json(
        output / "named_replay/replay_check.json",
        {
            "max_error": 0.0,
            "receipt_count": 3,
            "history_only_inputs": True,
            "label_store_loaded": False,
            "scenario_shape": list(first.shape),
        },
        immutable=True,
    )
    return receipts


def run(args):
    project = args.project.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    original = json.loads((project / "config/modeling/response_v2/stock_pilot.json").read_text())
    all_frames = {}
    fits = []
    prepared = {}
    start = time.perf_counter()
    for lag in (0, 1):
        protocol = {**original, "bar_lag_sessions": lag}
        directory = output / ("lag_" + str(lag))
        cases, audit = prepare(project, directory, protocol)
        prepared[lag] = (cases, audit)
        print(
            json.dumps(
                {
                    "stage": "validated_financial_pilot_inputs",
                    "lag": lag,
                    "support": audit["support"],
                }
            ),
            flush=True,
        )
    if args.prepare_only:
        return {"status": "financial_pilot_inputs_prepared", "financial_fits": 0}
    write_json(
        output / "execution_contract.json",
        {
            "code_hash": source_hash(),
            "protocol": original,
            "data_hashes": {str(k): v[1]["data_hash"] for k, v in prepared.items()},
            "scope": "Authorized WIKI-period pilot; full-period gate acceptance remains separate",
        },
        immutable=True,
    )
    for lag, (cases, audit) in prepared.items():
        directory = output / ("lag_" + str(lag))
        ridge = ridge_fit(cases, lag)
        write_json(directory / "ridge.json", ridge, immutable=True)
        for baseline in original["baselines"]:
            frame = evaluate(
                cases,
                directory / "baselines" / baseline,
                baseline,
                61111,
                lag,
                lambda t, k=baseline, c=cases, delay=lag, r=ridge: baseline_draws(
                    k, c, t, delay, r
                ),
            )
            all_frames[lag, baseline] = frame
        seeds = original["seeds"] if not lag else original["lag_sensitivity_seeds"]
        for arm in ARMS:
            frames = []
            for seed in seeds:
                model_dir = directory / arm / ("seed_" + str(seed))
                model, result = fit_stock(cases, model_dir, arm, seed, lag, audit["data_hash"])
                fits.append(result)
                frame = evaluate(
                    cases,
                    model_dir,
                    arm,
                    seed,
                    lag,
                    lambda t, m=model, c=cases, delay=lag: stock_draws(m, c.input_view(), t, delay)[
                        0
                    ],
                )
                frames.append(frame)
            all_frames[lag, arm] = pd.concat(frames, ignore_index=True)
    selection = {}
    for (lag, arm), frame in all_frames.items():
        if lag:
            continue
        chosen = frame.loc[frame.stage.eq("select") & frame.supported & frame.issuer_fold.eq("fit")]
        selection[arm] = float(
            chosen.groupby(["horizon", "origin", "security_id"])
            .normalized_crps.mean()
            .groupby(["horizon", "origin"])
            .mean()
            .groupby("horizon")
            .mean()
            .mean()
        )
    winner = min(selection, key=selection.get)
    write_json(
        output / "selection.json",
        {
            "selected": winner,
            "scores": selection,
            "delivery_seed": 61111,
            "criterion": original["selection"],
            "scope": original["scope"],
        },
        immutable=True,
    )
    comparisons = {}
    for lag in (0, 1):
        for other in ("DIRECT", "FIXED", "RIDGE"):
            a = all_frames[lag, "JEPA"].loc[lambda f: f.stage.eq("score")].copy()
            b = all_frames[lag, other].loc[lambda f: f.stage.eq("score")].copy()
            if set(a.seed) != set(b.seed):
                b = pd.concat(
                    [b.assign(seed=s) for s in sorted(a.seed.unique())], ignore_index=True
                )
            comparisons["lag_" + str(lag) + "_JEPA_minus_" + other] = {
                str(h): {
                    str(block): paired(a, b, prepared[lag][0].panel.sessions, block, h)
                    for block in (20, 60, 120)
                }
                for h in HORIZONS
            }
    write_json(output / "paired_score_comparisons.json", comparisons, immutable=True)
    scorecards = {}
    for (lag, arm), frame in all_frames.items():
        # Average seeds before date/issuer reductions; do not inflate observation counts.
        supported = frame.loc[frame.supported].copy()
        keys = [
            "stage",
            "origin",
            "security_id",
            "issuer_id",
            "symbol",
            "horizon",
            "issuer_fold",
            "lead",
            "lag",
        ]
        numeric = [
            c
            for c in supported.select_dtypes(include=[np.number]).columns
            if c not in keys + ["seed"]
        ]
        pooled = supported.groupby(keys, as_index=False)[numeric].mean()
        pooled["supported"] = True
        scorecards["lag_" + str(lag) + "/" + arm] = {
            stage: summary(pooled.loc[pooled.stage.eq(stage)])
            for stage in ("select", "calibrate", "score")
        }
    write_json(output / "scorecard.json", scorecards, immutable=True)
    chosen = all_frames[0, winner]
    chosen = chosen.loc[chosen.seed.eq(61111)]
    overlay = fit_display_calibration(
        chosen, start=original["calibrate"][0], end=original["calibrate"][1]
    )
    write_json(output / "display_calibration.json", overlay, immutable=True)
    calibrated = apply_display_calibration(chosen.loc[chosen.stage.eq("score")], overlay)
    frame_write(output / "calibrated_score.parquet", calibrated)
    cases = prepared[0][0]
    receipts = replay(
        output / "lag_0",
        output / "lag_0" / winner / "seed_61111",
        cases,
        winner,
        json.loads((output / "lag_0/ridge.json").read_text()),
    )
    result = {
        "status": "retrospective_financial_pilot_complete",
        "financial_fits": len(fits),
        "fit_results": fits,
        "selected_family": winner,
        "selection_F": selection[winner],
        "scope": original["scope"],
        "source_code_hash": source_hash(),
        "elapsed_seconds": time.perf_counter() - start,
        "named_replay_receipts": len(receipts),
        "full_study_gate_passed": False,
        "JEPA_claim": "Compare paired scorecard, controls, seeds and calibration; no automatic win",
        "limitations": [
            "Final-vintage archive and assumed availability with one-session sensitivity",
            "Event/exit missing outcomes; only one heldout issuer survives into scoring",
            "2017-2018 development evidence lies within the later full-study fitting period",
            "No basket/path, trading-profit, exposure-change or identity-migration validation",
        ],
    }
    write_json(output / "pilot_result.json", result, immutable=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    result = run(parser.parse_args())
    print(json.dumps({k: v for k, v in result.items() if k != "fit_results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
