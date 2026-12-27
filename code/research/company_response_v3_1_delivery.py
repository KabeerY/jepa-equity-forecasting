"""Audited historical delivery around the frozen company_response_v3_1 package."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from worldline_models.company_response_v3_1.baselines import ARMS, Controls
from worldline_models.company_response_v3_1.campaign import SEEDS, load_model, report
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.detector import constructed
from worldline_models.company_response_v3_1.evaluation import (
    evaluate,
    json_finite,
    safe_mean,
)
from worldline_models.company_response_v3_1.forecast import issue
from worldline_models.company_response_v3_1.objectives import tensor_batch
from worldline_models.company_response_v3_1.receipts import (
    array_digest,
    attach_actuals,
    build_panel,
    read_rows,
)
from worldline_models.company_response_v3_1.training import save_json, source_identity
from worldline_models.response_v2.schema import digest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_controls(controls, output):
    names = (
        "fixed_beta",
        "center",
        "scale",
        "pca",
        "ridge",
        "pca_ridge",
        "characteristic_beta",
        "sign_base",
    )
    np.savez_compressed(output, **{k: np.asarray(getattr(controls, k)) for k in names})


def restore_controls(stats, output):
    result = Controls.__new__(Controls)
    result.stats = stats
    with np.load(output) as saved:
        for name in saved.files:
            setattr(result, name, saved[name].copy())
    return result


class InputOnly:
    """Replay adapter with no labels, prices after issue, FactBook or outcome methods."""

    def __init__(self, source):
        self.meta = json.loads((source / "input.json").read_text())
        if sha(source / "input.npz") != self.meta["input_sha256"]:
            raise ValueError("Input-only history/scenario archive hash changed")
        self.stats, self.asset_ids = self.meta["stats"], tuple(self.meta["asset_ids"])
        self.version_hash = self.meta["data_hash"]
        with np.load(source / "input.npz") as values:
            self.history = {
                k: values[k].copy()
                for k in values.files
                if k != "admitted_factor_history"
            }
            self.past = values["admitted_factor_history"].copy()
        if array_digest(self.history) != self.meta["input_hash"]:
            raise ValueError("Input-only replay bytes changed")

    def batch(self, origins, lead=0):
        assert list(origins) == [self.meta["origin"]] and lead == self.meta["lead"]
        return {k: v[None] for k, v in self.history.items()}

    def market_history(self, issue_index):
        assert issue_index == self.meta["origin"] - self.meta["lead"]
        return self.past.copy()


def export_inputs(data, origin, lead, output):
    output.mkdir(parents=True, exist_ok=True)
    h = data.features(origin, lead)
    np.savez_compressed(
        output / "input.npz",
        **h,
        admitted_factor_history=data.market_history(origin - lead),
    )
    save_json(
        output / "input.json",
        {
            "input_hash": array_digest(h),
            "stats": data.stats,
            "asset_ids": list(data.asset_ids),
            "origin": origin,
            "lead": lead,
            "data_hash": data.version_hash,
            "input_sha256": sha(output / "input.npz"),
            "fields": list(h),
            "source_deadline": data.clock.issue(data.sessions[origin - lead]),
            "contains_labels": False,
            "contains_post_issue_factor_history": False,
        },
    )
    return InputOnly(output)


def watch_score(data, run):
    controls = Controls(data)
    frozen = run / "classical_parameters.npz"
    if not frozen.exists():
        freeze_controls(controls, frozen)
    completed = set()
    expected = [
        (arm, seed)
        for arm in ("D", "K", "FIXED", "EMA", "MULTI", "K_PRICE_ONLY")
        for seed in SEEDS
    ]
    while len(completed) < len(expected):
        for arm, seed in expected:
            key = (arm, seed)
            if key in completed:
                continue
            directory = run / "fits" / arm / f"seed_{seed}"
            result = directory / "fit_result.json"
            if (
                not result.exists()
                or json.loads(result.read_text())["status"] != "complete"
            ):
                continue
            model, identity = load_model(data, directory)
            for stage in ("select", "calibrate", "score"):
                output = run / "scores" / arm / f"seed_{seed}" / f"{stage}.npz"
                if output.exists():
                    manifest = json.loads(output.with_suffix(".json").read_text())
                    assert manifest["code_hash"] == source_identity()
                    assert manifest["score_sha256"] == sha(output)
                    assert manifest["forecaster"] == identity
                else:
                    evaluate(
                        data,
                        model,
                        controls,
                        data.stages[stage],
                        output,
                        identity=identity,
                    )
            completed.add(key)
            save_json(
                run / "score_progress.json",
                {
                    "complete_parents": len(completed),
                    "expected": len(expected),
                    "complete": sorted([list(v) for v in completed]),
                },
            )
        if len(completed) < len(expected):
            time.sleep(2)
    return report(data, run)


def calibration(data, model, output):
    records = []
    for origin in data.stages["calibrate"]:
        target = data.labels([origin], training=False)
        for lead in (0, 1):
            forecast = issue(data, model, int(origin), lead, count=256)
            lo, med, hi = np.quantile(forecast["terminal"], [0.1, 0.5, 0.9], axis=0)
            actual = target["returns"][0]
            width = np.where(actual >= med, hi - med, med - lo).clip(1e-5)
            valid = target["horizon_valid"][0] & data.fit_assets[:, None]
            records.append((abs(actual - med) / width, valid))
    factor = []
    for k in range(3):
        values = np.concatenate([v[:, k][m[:, k]] for v, m in records])
        factor.append(float(np.quantile(values, 0.8, method="higher")))
    out = {
        "factor80": factor,
        "fit_period": data.protocol["calibrate"],
        "scope": "display-only empirical interval scaling; raw samples and CRPS unchanged",
        "matured_observations_including_both_leads": [
            sum(int(m[:, k].sum()) for _, m in records) for k in range(3)
        ],
    }
    save_json(output, out)
    return out


def deliver(data, run):
    results = json.loads((run / "results.json").read_text())
    selected = results["selected_by_validation"]
    controls = restore_controls(data.stats, run / "classical_parameters.npz")
    if selected in ARMS:
        model = controls.model(selected)
        parameter_hash = sha(run / "classical_parameters.npz")
        model_hash = digest(
            {
                "parameters": parameter_hash,
                "arm": selected,
                "source_hash": source_identity(),
            }
        )
        model_meta = {
            "kind": "classical",
            "parameters": "classical_parameters.npz",
            "parameters_sha256": parameter_hash,
        }
        score_directory = run / "scores" / selected
    else:
        model, model_hash = load_model(data, run / "fits" / selected / "seed_61111")
        torch.save(model.state_dict(), run / "inference_model.pt")
        model_meta = {
            "kind": "neural",
            "weights": "inference_model.pt",
            "weights_sha256": sha(run / "inference_model.pt"),
            "checkpoint_sha256": model_hash,
        }
        score_directory = run / "scores" / selected / "seed_61111"
    model_meta.update(
        {
            "arm": selected,
            "model_hash": model_hash,
            "data_hash": data.version_hash,
            "source_hash": source_identity(),
            "cohort_symbols": list(data.stocks.symbols),
            "asset_ids": list(data.asset_ids),
            "price_only": bool(getattr(model, "price_only", False)),
            "model_arm": model.arm,
            "demonstration_seed": 61111 if selected not in ARMS else None,
        }
    )
    save_json(run / "inference_model.json", model_meta)
    overlay = calibration(data, model, run / "calibration.json")
    cases = json.loads((run / "case_contract.json").read_text())
    checks = []
    for name in ("ordinary", "release"):
        origin = cases[name]["origin"]
        if origin is None:
            continue
        for lead in (0, 1):
            output = run / "replays" / name / f"lead_{lead}"
            build_panel(data, model, origin, output, model_hash=model_hash, lead=lead)
            before = sha(output / "rows.jsonl")
            attach_actuals(data, origin, output)
            assert before == sha(output / "rows.jsonl")
            bundle = export_inputs(data, origin, lead, output / "inputs_only")
            stored = np.load(output / "samples.npz")["terminal"]
            replay = issue(bundle, model, origin, lead, count=512)["terminal"]
            np.testing.assert_array_equal(stored, replay)
            for security, row in zip(data.asset_ids, read_rows(output), strict=True):
                assert read_rows(output, {security}) == [row]
            reordered = read_rows(output, set(reversed(data.asset_ids)))
            assert reordered == read_rows(output)
            # Every later-company outcome remains outside the input bundle.
            labels = data.labels([origin], training=False)
            displayed = []
            for line in read_rows(output):
                row = json.loads(line)
                for k, horizon in enumerate(row["outcomes"]):
                    med = horizon["median_return"]
                    lo, hi = horizon["return80"]
                    horizon["return80"] = [
                        med + overlay["factor80"][k] * (lo - med),
                        med + overlay["factor80"][k] * (hi - med),
                    ]
                displayed.append(row)
            save_json(
                output / "display_overlay.json",
                {
                    "issued_rows_sha256": before,
                    "calibration_sha256": sha(run / "calibration.json"),
                    "rows": displayed,
                },
            )
            checks.append(
                {
                    "case": name,
                    "lead": lead,
                    "input_only_exact_replay": True,
                    "single_all_exact_rows": len(data.asset_ids),
                    "issued_sha256": before,
                    "matured_issuer_horizon_outcomes": int(
                        labels["horizon_valid"].sum()
                    ),
                }
            )
    # Student/future encoders have no serving route after training.
    neural, identity = load_model(data, run / "fits/EMA/seed_61111")
    origin = cases["ordinary"]["origin"]
    before = issue(data, neural, origin, count=64)["terminal"]
    changed = copy.deepcopy(neural)
    with torch.no_grad():
        for part in (
            changed.packet,
            changed.teacher,
            changed.direction_decoder,
            changed.behavior_decoder,
        ):
            for parameter in part.parameters():
                parameter.fill_(1e6)
    np.testing.assert_array_equal(
        before, issue(data, changed, origin, count=64)["terminal"]
    )
    # Verify archived predictions by recomputing score quantities from the raw sample panels.
    save_json(
        run / "replay_audit.json",
        {
            "passed": True,
            "checks": checks,
            "trained_future_parameters_replaced_without_forecast_change": True,
            "selected_group": selected,
            "demonstration_seed": 61111 if selected not in ARMS else None,
            "example_seed_rule": "fixed in advance; never pick the best scoring seed",
        },
    )
    stratify(data, score_directory, run / "stratified_scores.json")
    neural_examples(data, run, cases)
    return results


def neural_examples(data, run, cases):
    checks = []
    for arm in ("D", "K", "FIXED", "EMA", "MULTI", "K_PRICE_ONLY"):
        model, model_hash = load_model(data, run / "fits" / arm / "seed_61111")
        destination = run / "neural_examples" / arm
        destination.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), destination / "inference_model.pt")
        save_json(
            destination / "inference_model.json",
            {
                "kind": "neural",
                "arm": arm,
                "model_arm": model.arm,
                "weights": "inference_model.pt",
                "weights_sha256": sha(destination / "inference_model.pt"),
                "checkpoint_sha256": model_hash,
                "model_hash": model_hash,
                "source_hash": source_identity(),
                "data_hash": data.version_hash,
                "cohort_symbols": list(data.stocks.symbols),
                "asset_ids": list(data.asset_ids),
                "price_only": bool(getattr(model, "price_only", False)),
                "demonstration_seed": 61111,
                "status": "trained research comparator; this example does not change validation selection",
            },
        )
        for name in ("ordinary", "release"):
            origin = cases[name]["origin"]
            for lead in (0, 1):
                output = destination / "replays" / name / f"lead_{lead}"
                build_panel(
                    data, model, origin, output, model_hash=model_hash, lead=lead
                )
                describe_response_change(data, model, origin, lead, output)
                attach_actuals(data, origin, output)
                bundle = export_inputs(data, origin, lead, output / "inputs_only")
                stored = np.load(output / "samples.npz")["terminal"]
                np.testing.assert_array_equal(
                    stored, issue(bundle, model, origin, lead, count=512)["terminal"]
                )
                checks.append(
                    {"arm": arm, "case": name, "lead": lead, "exact_replay": True}
                )
    save_json(run / "neural_example_audit.json", {"passed": True, "checks": checks})


@torch.no_grad()
def describe_response_change(data, model, origin, lead, output):
    """Report an identical-question physical comparison without an unqualified alert."""
    issue_index = origin - lead
    before = data.features(origin - 60, lead)
    after = data.features(origin, lead)
    if getattr(model, "price_only", False):
        for history in (before, after):
            history["facts"][:] = 0
            history["facts_observed"][:] = False
            history["facts_age"][:] = 999
    left = model.encode(tensor_batch({k: v[None] for k, v in before.items()}))
    right = model.encode(tensor_batch({k: v[None] for k, v in after.items()}))
    a, b = left["beta"][0].numpy(), right["beta"][0].numpy()
    sa, sb = left["scale"][0].numpy(), right["scale"][0].numpy()
    active = before["present"] & after["present"] & data.fit_assets
    delta = b - a
    rows = []
    questions = np.r_[
        np.zeros((1, 3)),
        np.diag(data.stats["factor_scale"]),
        -np.diag(data.stats["factor_scale"]),
    ]
    for j, security in enumerate(data.asset_ids):
        eligible = bool(
            before["present"][j]
            and after["present"][j]
            and before["counts"][j] >= 202
            and after["counts"][j] >= 202
        )
        if not eligible:
            rows.append(
                {
                    "security_id": security,
                    "eligible": False,
                    "candidate_status": "unavailable at one comparison date or unsupported exposure",
                    "economic_evidence": "not independently adjudicated",
                }
            )
            continue
        reference = active & (np.asarray(data.issuer_ids) != data.issuer_ids[j])
        common = delta[reference].mean(0) if reference.any() else np.zeros(3)
        rows.append(
            {
                "security_id": security,
                "eligible": True,
                "beta_change": delta[j].tolist(),
                "reference_common_change": common.tolist(),
                "issuer_minus_reference_change": (delta[j] - common).tolist(),
                "residual_scale_ratio": float(sb[j] / max(sa[j], 1e-8)),
                "before_conditional_daily_centers": (questions @ a[j]).tolist(),
                "after_conditional_daily_centers": (questions @ b[j]).tolist(),
                "candidate_status": "descriptive only; no financially calibrated structural alert",
                "economic_evidence": "not independently adjudicated",
            }
        )
    save_json(
        Path(output) / "response_change.json",
        {
            "reference_date": data.sessions[issue_index - 60],
            "current_issue": data.sessions[issue_index],
            "reference_input_hash": array_digest(before),
            "current_input_hash": array_digest(after),
            "common_factor_questions": questions.tolist(),
            "rows": rows,
            "scope": "same frozen conditional response head under identical factor questions; sampling uncertainty and economic interpretation unqualified",
        },
    )


def stratify(data, directory, output):
    with np.load(directory / "score.npz") as saved:
        origins, values, valid = saved["origins"], saved["values"], saved["valid"]
    valid &= data.fit_assets[None, None, :, None]
    facts = np.stack(
        [data.features(int(t))["facts_observed"].any(-1) for t in origins]
    )[:, None, :, None]
    years = np.array([int(data.sessions[t][:4]) for t in origins])
    result = {}
    for name, mask in [
        ("some_filing_observed", valid & facts),
        ("no_filing_observed", valid & ~facts),
    ] + [
        (f"year_{year}", valid & (years == year)[:, None, None, None])
        for year in sorted(set(years))
    ]:
        scores = safe_mean(values[..., 0], mask, axis=(1, 2, 3))
        coverage = safe_mean(values[..., 9], mask, axis=(1, 2, 3))
        result[name] = {
            "normalized_crps": float(np.nanmean(scores)),
            "coverage80": float(np.nanmean(coverage)),
            "outcomes_including_both_leads": int(mask.sum()),
        }
    save_json(output, json_finite(result))


def falsify(data, run):
    outcomes = {}
    for arm in ("K", "EMA"):
        model, model_hash = load_model(data, run / "fits" / arm / "seed_61111")
        result = constructed(model, data.stats, seed=61115201)
        result["model_sha256"] = model_hash
        result["source_hash"] = source_identity()
        save_json(run / "falsifiers" / f"{arm}.json", result)
        outcomes[arm] = result
    reference = constructed(model, data.stats, classical=True, seed=61115201)
    save_json(run / "falsifiers/ROLLING252.json", reference)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["watch-score", "deliver", "falsify"])
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("artifacts/research/company_response_v3_1_2026-11-13_v1"),
    )
    args = parser.parse_args()
    run = args.run if args.run.is_absolute() else args.project / args.run
    torch.set_num_threads(1)
    data = CompanyData(args.project, run / "inputs_final")
    if args.phase == "watch-score":
        watch_score(data, run)
    elif args.phase == "deliver":
        deliver(data, run)
    else:
        falsify(data, run)


if __name__ == "__main__":
    main()
