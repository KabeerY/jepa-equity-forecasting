"""Frozen Phase-1 confirmation, controls, calibration and separate M6."""

from __future__ import annotations

import argparse
import gc

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from .assessment import auxiliary_from_readout, paired_uncertainty, score, task_means
from .campaign import should_extend, verify_freeze
from .classical import fit_controls, predict_control
from .common import CONFIG, PROJECT, RUN, read, save, sha, utc
from .data import Dataset
from .distributions import log_prob, numpy_scores, cdf
from .features import readout_parameters
from .metrics import chunks, date_mean
from .model import ForecastModel
from .readouts import (
    CompactHead,
    designs,
    fit_nonlinear,
    fit_ridge,
    nonlinear_predict,
    ridge_predict,
)


def freeze_component():
    verify_freeze()
    target = RUN / "evaluation_freeze.json"
    folder = PROJECT / "code/research/worldline_final"
    paths = [
        folder / name
        for name in (
            "features.py",
            "readouts.py",
            "classical.py",
            "ipca.py",
            "assessment.py",
            "evaluation.py",
            "runtime.py",
            "change.py",
            "economic.py",
            "controls_worker.py",
        )
    ]
    paths += [
        PROJECT
        / "docs/research_examples/2026-11-16/final_campaign/M6_CASE_REGISTER.json",
        PROJECT
        / "docs/research_examples/2026-11-16/final_campaign/EVALUATION_CONTRACT.md",
    ]
    files = {str(p.relative_to(PROJECT)): sha(p) for p in paths}
    if target.exists():
        assert read(target)["files"] == files, (
            "Evaluation code changed after freeze; defect review required"
        )
    else:
        save(
            target,
            {
                "at": utc(),
                "files": files,
                "new_development_predictions_opened": False,
                "later_dates_already_inspected_in_prior_studies": True,
            },
        )


def prediction_path(name, fold):
    return RUN / "predictions" / name / (fold + ".npz")


def save_prediction(path, parameters, aux):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temp,
        weights=parameters[0],
        location=parameters[1],
        scale=parameters[2],
        auxiliary=aux,
    )
    temp.replace(path)


def read_prediction(path):
    arrays = np.load(path, allow_pickle=False)
    return tuple(arrays[key] for key in ("weights", "location", "scale")), arrays[
        "auxiliary"
    ]


@torch.no_grad()
def neural_prediction(checkpoint, data, name, device="mps"):
    path = prediction_path(name, data.fold)
    if path.exists():
        return read_prediction(path)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = ForecastModel(payload["spec"]).to(device).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    arrays = {
        key: []
        for key in ("weights", "location", "scale", "conditional", "risk", "activity")
    }
    normal = read(RUN / "target_normalization.json")
    for rows in chunks(np.arange(len(data)), 512):
        batch = data.batch(rows, device)
        u = torch.where(batch["condition_mask"][..., None], batch["condition"], 0)
        result = model(batch, u)
        for key in ("weights", "location", "scale"):
            arrays[key].append(result[key].cpu().numpy())
        arrays["conditional"].append(result["conditional_location"][:, 2].cpu().numpy())
        arrays["risk"].append(
            (
                batch["sigma_daily"].log()
                + normal["risk"]["center"]
                + normal["risk"]["scale"] * result["risk_delta"]
            )
            .cpu()
            .numpy()
        )
        arrays["activity"].append(
            (
                normal["activity"]["center"]
                + normal["activity"]["scale"] * result["activity"]
            )
            .cpu()
            .numpy()
        )
    arrays = {key: np.concatenate(values) for key, values in arrays.items()}
    parameters = tuple(arrays[key] for key in ("weights", "location", "scale"))
    aux = np.column_stack([arrays[key] for key in ("conditional", "risk", "activity")])
    save_prediction(path, parameters, aux)
    model = None
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return parameters, aux


def calibration(parameters, data):
    role = np.isin(data.data["role"], ["fit", "issuer_validation"])
    dates = np.asarray(data.data["date_index"])
    multiplier = []
    for j in range(3):
        valid = role & data.data["target_mask"][:, j]
        y = torch.tensor(np.asarray(data.data["target"][valid, j]), dtype=torch.float64)
        w, m, s = [
            torch.tensor(np.asarray(array[valid, j]), dtype=torch.float64)
            for array in parameters
        ]
        day = dates[valid]

        def objective(log_scale):
            value = -log_prob(y, w, m, (s * np.exp(log_scale)).clamp(1e-5, 3)).numpy()
            return date_mean(value, np.ones(len(value), bool), day)

        result = minimize_scalar(
            objective,
            bounds=(np.log(0.5), np.log(3)),
            method="bounded",
            options={"xatol": 1e-5},
        )
        assert result.success and np.isfinite(result.fun)
        multiplier.append(float(np.exp(result.x)))
    return {
        "scale_multipliers": multiplier,
        "calibration_year": 2020,
        "criterion": "equal-date NLL on past matured outcomes, fit/issuer_validation only",
        "location_unchanged": True,
        "search_bounds": [0.5, 3.0],
    }


def adjusted(parameters, calibrator):
    w, m, s = parameters
    factor = np.asarray(calibrator["scale_multipliers"])[None, :, None]
    return w, m, np.clip(s * factor, 1e-5, 3).astype(np.float32)


def benchmark_record(name, provider, view):
    folder = RUN / "scores" / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        return read(folder / "complete.json")
    cal_data = Dataset("calibrate", view)
    cal_parameters, _ = provider(cal_data)
    calibrator = calibration(cal_parameters, cal_data)
    save(folder / "calibration.json", calibrator)
    data = Dataset("development", view, source=cal_data.source)
    parameters, aux = provider(data)
    record = {
        "name": name,
        "view": view,
        "roles": {},
        "calibrator": calibrator,
        "financial_evidence": "already-inspected later development, not prospective confirmation",
    }
    roles = ("fit", "issuer_validation", "issuer_holdout", "protected_original_cohort")
    assert set(np.unique(data.data["role"])) <= set(roles)
    for role in roles:
        if not np.any(data.data["role"] == role):
            continue
        raw, daily = score(parameters, aux, data, role)
        calibrated, _ = score(adjusted(parameters, calibrator), aux, data, role)
        record["roles"][role] = {"raw": raw, "calibrated": calibrated}
        np.save(folder / (role + "_daily.npy"), daily)
        if role == "fit":
            # Complete calendar slices, always shown, never selected by result.
            issues = np.unique(data.data["issue"])
            sessions = data.source.sessions[issues]
            record["year_slices"] = {
                str(year): task_means(
                    daily[np.char.startswith(sessions, str(year))]
                ).tolist()
                for year in (2023, 2024, 2025, 2026)
            }
            np.save(folder / "sessions.npy", sessions)
    save(folder / "complete.json", record)
    return record


def representative(parents, criterion):
    return min(
        parents, key=lambda p: (p["status"]["best"][criterion], p["identity"]["seed"])
    )


def common_heads(f5):
    cfg = read(CONFIG)
    folder = RUN / "stages"
    path = folder / "F5_readouts.json"
    if path.exists():
        return read(path)
    items = f5["parents"]
    view = items[0]["identity"]["view"]
    fit_data, selection = Dataset("fit", view), Dataset("select", view)
    descriptors = []
    for parent in items:
        name = parent["name"]
        checkpoint = RUN / "stage_checkpoints/F5" / name / "best_response.pt"
        design_fit, design_select = (
            designs(fit_data, checkpoint),
            designs(selection, checkpoint),
        )
        fit_ridge(
            name, parent["identity"], fit_data, selection, design_fit, design_select
        )
        descriptors.append(
            {
                "name": name,
                "identity": parent["identity"],
                "checkpoint": str(checkpoint.relative_to(RUN)),
            }
        )
    passes, decisions = 12, []
    while True:
        groups = {}
        for item in descriptors:
            checkpoint = RUN / item["checkpoint"]
            train_design, validation_design = (
                designs(fit_data, checkpoint),
                designs(selection, checkpoint),
            )
            result = fit_nonlinear(
                item["name"],
                item["identity"],
                fit_data,
                selection,
                train_design,
                validation_design,
                passes,
            )
            groups.setdefault(item["identity"]["objective"], []).append(result)
        reasons = should_extend(groups, passes, cfg["extension_relative_improvement"])
        decisions.append({"passes": passes, "reasons": reasons})
        if not reasons or passes >= 24:
            break
        passes += 2
    result = {
        "parents": descriptors,
        "fits": len(descriptors) * 2,
        "maximum": 30,
        "nonlinear_matched_passes": passes,
        "extension_decisions": decisions,
        "input": "frozen encoder z plus identical prior/history/filing bypass; predictor codes not included",
        "selection": "response-state on issuer_validation 2019; six ridge penalties, one nonlinear configuration",
    }
    save(path, result)
    return result


def head_provider(descriptor, family):
    checkpoint = RUN / descriptor["checkpoint"]
    name = descriptor["name"] + "_" + family
    payload = torch.load(
        RUN / "readouts" / name / "model.pt", map_location="cpu", weights_only=False
    )

    def provider(data):
        path = prediction_path(name, data.fold)
        if path.exists():
            return read_prediction(path)
        design = designs(data, checkpoint)
        if family == "ridge":
            prediction = ridge_predict(payload["candidate"], design, data)
        else:
            model = CompactHead(payload["width"]).to("mps").eval()
            model.load_state_dict(payload["state_dict"])
            prediction = nonlinear_predict(model, design, data, "mps")
            model = None
            torch.mps.empty_cache()
        parameters, aux = (
            readout_parameters(prediction, data),
            auxiliary_from_readout(prediction, data),
        )
        save_prediction(path, parameters, aux)
        return parameters, aux

    return provider


def select_baseline_family_members(records):
    groups = {}
    for record in records:
        name = record["name"]
        family = (
            name.rsplit("_", 1)[0]
            if name.startswith(("TREE_", "RIDGE_", "PCA_RIDGE_", "IPCA_"))
            else name
        )
        groups.setdefault(family, []).append(record)
    chosen = set()
    for members in groups.values():
        for criterion in ("forecast_score", "response_score"):
            best = min(r["validation"][criterion] for r in members)
            eligible = [
                r for r in members if r["validation"][criterion] <= best * 1.005
            ]

            def complexity(record):
                if "penalty" in record:
                    return (-record["penalty"], record["name"])
                if "configuration" in record:
                    return (record["configuration"]["leaves"], record["name"])
                return (record.get("rank", 0), record["name"])

            chosen.add(min(eligible, key=complexity)["name"])
    return sorted(chosen)


def select_architecture(f5, controls, chosen, view):
    # All native families get the same three paired seeds for family selection.
    ledger = read(RUN / "parent_ledger.json")["parents"]
    seeds = read(CONFIG)["seeds"]
    families = {}
    for name, entry in ledger.items():
        item = entry["identity"]
        if entry["completed_passes"] < 12 or item["seed"] not in seeds[:3]:
            continue
        family = (item["objective"], item["view"], item["spec"]["backbone"])
        status = read(RUN / "parents" / name / "status.json")
        families.setdefault(family, []).append(
            {"name": name, "identity": item, "status": status}
        )
    candidates = []
    for family, parents in families.items():
        if len(parents) != 3:
            continue
        objective, information, backbone = family
        counts = {"attention": 706966, "gru": 640150, "tcn": 688406}
        candidates.append(
            {
                "name": "native_" + "_".join(family),
                "kind": "native",
                "validation_serving_score": float(
                    np.mean([p["status"]["best"]["serving_score"] for p in parents])
                ),
                "family": list(family),
                "view": information,
                "paired_family_selection_seeds": seeds[:3],
                "complexity": [
                    20,
                    counts[backbone],
                    ("SUP", "FIXED", "MARKET_JEPA", "PRIOR_JEPA").index(objective),
                    information == "X",
                ],
                "parents": parents,
            }
        )
    for record in controls["records"]:
        name = record["name"]
        order = (
            0
            if name.startswith("ZERO")
            else 2
            if name.startswith("FACTOR")
            else 5
            if name.startswith("IPCA")
            else 8
            if "RIDGE" in name
            else 10
        )
        candidates.append(
            {
                "name": name,
                "kind": "classical",
                "view": view,
                "validation_serving_score": record["validation"]["forecast_score"],
                "complexity": [
                    order,
                    record.get("configuration", {}).get(
                        "leaves", record.get("rank", 0)
                    ),
                    -record.get("penalty", 0),
                    name,
                ],
            }
        )
    minimum = min(c["validation_serving_score"] for c in candidates)
    tied = [c for c in candidates if c["validation_serving_score"] <= minimum * 1.005]
    selected = min(tied, key=lambda c: c["complexity"])
    if selected["kind"] == "native":
        family = selected["family"]
        parents = []
        for name, entry in ledger.items():
            item = entry["identity"]
            if [item["objective"], item["view"], item["spec"]["backbone"]] == family:
                parents.append(
                    {
                        "name": name,
                        "identity": item,
                        "status": read(RUN / "parents" / name / "status.json"),
                    }
                )
        pick = representative(parents, "serving_score")
        selected = dict(
            selected,
            representative_parent=pick["name"],
            checkpoint=str(
                (RUN / "parents" / pick["name"] / "best_serving.pt").relative_to(RUN)
            ),
        )
    research = [p for p in f5["parents"] if p["identity"]["objective"] == chosen]
    pick = representative(research, "response_score")
    return {
        "at": utc(),
        "JEPA_research": {
            "objective": chosen,
            "view": view,
            "representative_parent": pick["name"],
            "checkpoint": str(
                (
                    RUN / "stage_checkpoints/F5" / pick["name"] / "best_response.pt"
                ).relative_to(RUN)
            ),
            "five_seed_policy": "all scored; representative selected on 2019 response validation with fixed seed order",
        },
        "practical_reference": selected,
        "serving_candidates": candidates,
        "relative_serving_tie": 0.005,
        "best_validation_serving_score": minimum,
        "simpler_tie_rule": "zero/EWMA, factor, latent IPCA, ridge/PCA, tree, native; then fixed complexity/seed order",
        "later_results_used_for_selection": False,
        "phase2_approved": False,
        "diagnostic_slots_fit": 0,
        "new_successor_campaign": False,
    }


def uncertainty(f5, chosen):
    cfg = read(CONFIG)
    parents = f5["parents"]
    arms = ("SUP", "FIXED", chosen)
    result = {}
    for family in ("native_response", "ridge", "nonlinear"):
        arrays = {}
        sessions = None
        for arm in arms:
            records = sorted(
                (p for p in parents if p["identity"]["objective"] == arm),
                key=lambda p: p["identity"]["seed"],
            )
            paths = [RUN / "scores" / (p["name"] + "_" + family) for p in records]
            arrays[arm] = np.stack([np.load(path / "fit_daily.npy") for path in paths])
            observed_sessions = np.load(paths[0] / "sessions.npy")
            if sessions is not None:
                np.testing.assert_array_equal(sessions, observed_sessions)
            sessions = observed_sessions
        result[family] = {
            str(block): paired_uncertainty(
                arrays[chosen],
                {name: arrays[name] for name in ("SUP", "FIXED")},
                sessions,
                repetitions=cfg["bootstrap_repetitions"],
                block=block,
                seed=161166 + block,
            )
            for block in (63, 21, 126)
        }
    claims = {}
    for task in ("forecast", "response", "risk", "activity"):
        native = all(
            result["native_response"]["63"]["contrasts"][control][task][
                "minimum_1pct_and_positive_adjusted_interval"
            ]
            for control in ("SUP", "FIXED")
        )
        heads = all(
            result[family]["63"]["contrasts"][control][task]["relative_gain"] > 0
            for family in ("ridge", "nonlinear")
            for control in ("SUP", "FIXED")
        )
        claims[task] = {
            "native_practical_adjusted_gate": native,
            "both_common_heads_keep_direction": heads,
            "exploratory_JEPA_improvement_criterion": native and heads,
            "prospective_or_identity_claim": False,
        }
    result["task_claims"] = claims
    return result


def historical_receipts(forecaster):
    result = []
    for date in ("2019-06-28", "2020-06-30", "2026-08-26"):
        fold = (
            "select"
            if date[:4] == "2019"
            else "calibrate"
            if date[:4] == "2020"
            else "development"
        )
        observed = Dataset(fold, forecaster.view, source=forecaster.source)
        all_result = forecaster.predict_all(date, batch_size=173)
        by_name = {item["symbol"]: item for item in all_result["supported"]}
        for company in ("WFC", "AMZN", "AAPL", "MSFT"):
            one = forecaster.predict(company, date)
            if one["status"] != "supported_historical_forecast":
                result.append(one)
                continue
            batch = by_name[company]
            maximum = 0.0
            for h in ("1", "5", "20"):
                for key, value in one["forecasts"][h].items():
                    if isinstance(value, (int, float)):
                        maximum = max(maximum, abs(value - batch["forecasts"][h][key]))
                    else:
                        assert value == batch["forecasts"][h][key]
            assert maximum < 2e-5, maximum
            one["predict_all_maximum_absolute_difference"] = maximum
            one["batch_invariance_pass"] = True
            t = forecaster.issue_index(date)
            asset = int(np.flatnonzero(forecaster.names == company)[0])
            matches = np.flatnonzero(
                (observed.data["issue"] == t) & (observed.data["asset"] == asset)
            )
            one["matured_outcome_review"] = {}
            if len(matches) == 1:
                row = int(matches[0])
                # Outcomes are opened only after the issue-only receipt exists.
                out = forecaster.raw(t, [asset])
                parameters = tuple(out[key] for key in ("weights", "location", "scale"))
                actual = np.asarray(observed.data["target"][row : row + 1])
                scored = numpy_scores(actual, parameters)
                pit = cdf(
                    torch.tensor(actual, dtype=torch.float64),
                    *[torch.tensor(p, dtype=torch.float64) for p in parameters],
                ).numpy()
                for j, h in enumerate((1, 5, 20)):
                    if observed.data["target_mask"][row, j]:
                        one["matured_outcome_review"][str(h)] = {
                            "status": "matured_supported_outcome",
                            "observed_log_return": float(actual[0, j]),
                            "NLL": float(scored["nll"][0, j]),
                            "CRPS": float(scored["crps"][0, j]),
                            "PIT": float(pit[0, j]),
                            "interpretation": "forecast surprise; not a persistent-change or economic label",
                        }
                    else:
                        one["matured_outcome_review"][str(h)] = {
                            "status": "unmatured_or_unqualified_in_snapshot"
                        }
            result.append(one)
    save(RUN / "receipts/research_JEPA.json", result)
    return {
        "path": "receipts/research_JEPA.json",
        "requests": len(result),
        "known_input_only": True,
        "no_2021_numeric_read": True,
        "future_encoder_absent": True,
    }


def write_report(result):
    target = PROJECT / "docs/research_examples/2026-11-16/final_campaign/README.md"
    selected = result["selection"]
    lines = [
        "**WORLDLINE final Phase-1 selection record**",
        "",
        f"Completed {result['at']}. JEPA research objective: **{selected['JEPA_research']['objective']}**, information view **{selected['JEPA_research']['view']}**.",
        "",
        f"Practical reference selected on 2019 CRPS: **{selected['practical_reference']['name']}**. Both research and reference artifacts are retained.",
        "",
        "This comparison uses the known-close clock, new source admission, full eligible daily fit rows and fresh fit-only normalizers. Later financial dates were already inspected in prior work; these are exploratory results.",
        "",
        "| Task | Native gain and adjusted interval gate | Both common heads retain direction | JEPA exploratory criterion |",
        "|---|---|---|---|",
    ]
    for task, claim in result["paired_intervals"]["task_claims"].items():
        lines.append(
            f"| {task} | {claim['native_practical_adjusted_gate']} | {claim['both_common_heads_keep_direction']} | {claim['exploratory_JEPA_improvement_criterion']} |"
        )
    lines += [
        "",
        "All five seeds, ordinary and eight-contrast-adjusted intervals, 21/63/126-session block sensitivity, common heads, calibration and issuer/year slices remain in the machine-readable selection record.",
        "",
        "M6 remains an exploratory physical-response diagnostic. Synthetic and economic case results are separate; economic identity migration is not qualified. There is no automatic teacher-repair or successor architecture campaign.",
        "",
        "This record covers Phase 1 architecture selection. Annual evaluation and serving builds use separate fitting and calibration populations.",
        "",
        f"[Complete selection and scorecards]({RUN / 'PHASE1_SELECTION_RECORD.json'}) · [Frozen implementation](IMPLEMENTATION_CONTRACT.md) · [Frozen evaluation](EVALUATION_CONTRACT.md)",
    ]
    target.write_text("\n".join(lines) + "\n")


def seal_phase1():
    save(
        RUN / "CURRENT_STATUS.json",
        {
            "at": utc(),
            "status": "Phase 1 complete; selection record ready",
            "selection_record": "PHASE1_SELECTION_RECORD.json",
            "worker_finished": True,
            "phase2_selection_approval_required": True,
        },
    )
    files = {
        str(path.relative_to(RUN)): sha(path)
        for path in RUN.rglob("*")
        if path.is_file()
        and path.name not in ("PHASE1_MANIFEST.json", "worker.lock", "campaign.log")
        and not path.name.endswith(".tmp")
    }
    save(
        RUN / "PHASE1_MANIFEST.json",
        {
            "at": utc(),
            "files": files,
            "phase1_complete": True,
            "phase2_started": False,
            "reserved_2021_numeric_read": False,
            "parent_count": len(read(RUN / "parent_ledger.json")["parents"]),
            "readout_count": len(read(RUN / "readout_ledger.json")["fits"]),
            "all_older_namespaces_preserved": True,
            "external_files": {
                str(path.relative_to(PROJECT)): sha(path)
                for folder in (
                    PROJECT / "docs/research_examples/2026-11-16/final_campaign",
                    PROJECT / "artifacts/research/worldline_final_source_2026-11-16_v1",
                )
                for path in folder.rglob("*")
                if path.is_file()
            },
        },
    )
    verify_phase1()


def verify_phase1():
    manifest = read(RUN / "PHASE1_MANIFEST.json")
    for name, digest in manifest["files"].items():
        assert sha(RUN / name) == digest, name
    for name, digest in manifest["external_files"].items():
        assert sha(PROJECT / name) == digest, name
    return {
        "status": "verified",
        "files": len(manifest["files"]),
        "external_files": len(manifest["external_files"]),
    }


def main():
    freeze_component()
    assert (RUN / "training_complete.json").exists(), (
        "Forecaster fitting is not complete"
    )
    f5 = read(RUN / "stages/F5.json")
    view = read(RUN / "selections/F1_view.json")["view"]
    chosen = read(RUN / "selections/JEPA_validation.json")["objective"]
    fit_data, selection = Dataset("fit", view), Dataset("select", view)
    controls = fit_controls(fit_data, selection)
    # Validation-only strong-reference selection precedes any development scores.
    selection_record = select_architecture(f5, controls, chosen, view)
    save(RUN / "selections/architecture_validation.json", selection_record)
    readout_record = common_heads(f5)
    native_records = []
    for parent in f5["parents"]:
        checkpoint = RUN / "stage_checkpoints/F5" / parent["name"] / "best_response.pt"
        name = parent["name"] + "_native_response"
        native_records.append(
            benchmark_record(
                name,
                lambda data, checkpoint=checkpoint, name=name: neural_prediction(
                    checkpoint, data, name
                ),
                view,
            )
        )
    practical = selection_record["practical_reference"]
    practical_record = None
    if practical["kind"] == "native":
        name = "practical_reference_" + practical["representative_parent"]
        checkpoint = RUN / practical["checkpoint"]
        practical_record = benchmark_record(
            name,
            lambda data: neural_prediction(checkpoint, data, name),
            practical["view"],
        )
    head_records = []
    for descriptor in readout_record["parents"]:
        for family in ("ridge", "nonlinear"):
            name = descriptor["name"] + "_" + family
            head_records.append(
                benchmark_record(name, head_provider(descriptor, family), view)
            )
    # Every declared statistical family retains its validation-selected winner(s).
    baseline_names = select_baseline_family_members(controls["records"])
    if practical["kind"] == "classical" and practical["name"] not in baseline_names:
        baseline_names.append(practical["name"])
    baseline_records = []
    for name in baseline_names:

        def provider(data, name=name):
            path = prediction_path(name, data.fold)
            if path.exists():
                return read_prediction(path)
            parameters, aux = predict_control(controls, name, data)
            save_prediction(path, parameters, aux)
            return parameters, aux

        baseline_records.append(benchmark_record(name, provider, view))
    intervals = uncertainty(f5, chosen)
    save(RUN / "scores/paired_uncertainty.json", intervals)
    from .runtime import Forecaster

    research_parent = selection_record["JEPA_research"]["representative_parent"]
    model_wrappers = {}
    for arm in ("SUP", "FIXED", chosen):
        parents = [p for p in f5["parents"] if p["identity"]["objective"] == arm]
        selected = representative(parents, "response_score")
        checkpoint = (
            RUN / "stage_checkpoints/F5" / selected["name"] / "best_response.pt"
        )
        model_wrappers[arm] = Forecaster(checkpoint, "mps")
    from .change import run as synthetic_change
    from .economic import run as economic_change

    m6 = synthetic_change(
        {
            name: {"model": wrapper.model, "view": wrapper.view, "device": "mps"}
            for name, wrapper in model_wrappers.items()
        }
    )
    economic = economic_change(model_wrappers)
    receipts = historical_receipts(model_wrappers[chosen])
    result = {
        "at": utc(),
        "selection": selection_record,
        "native": native_records,
        "practical_reference_development": practical_record,
        "common_heads": head_records,
        "statistical_controls": baseline_records,
        "paired_intervals": intervals,
        "M6_synthetic": m6["qualification"],
        "M6_economic_status": economic["status"],
        "identity_migration_qualified": False,
        "research_parent": research_parent,
        "historical_receipts": receipts,
        "Phase1_status": "complete",
        "Phase2_status": "awaiting concrete architecture-selection approval",
        "new_research_branch_authorized": False,
    }
    save(RUN / "PHASE1_SELECTION_RECORD.json", result)
    write_report(result)
    seal_phase1()
    print(
        {
            "phase1": "complete",
            "phase2": "selection approval required",
            "worker_finished": True,
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.freeze_only:
        freeze_component()
    else:
        main()
