"""Verify completed constructed runs using each run's archived computation.

This reruns selected saved forecasts and mechanism queries, not optimization or
every historical experiment. No completed run artifacts are rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    run = args.run.resolve()
    reference = run
    if not (reference / "source_snapshot_manifest.json").exists():
        source_ref = read(run / "source_reference.json")
        reference = Path(source_ref["source_snapshot"]).parent
        assert sha(reference / "source_snapshot.tar.gz") == source_ref["archive_sha256"]
    archive = read(reference / "source_snapshot_manifest.json")
    assert sha(reference / "source_snapshot.tar.gz") == archive["archive_sha256"]
    for item in archive["files"]:
        assert sha(reference / "source_snapshot" / item["file"]) == item["sha256"]
    sys.path.insert(0, str(reference / "source_snapshot/code/modeling"))

    import numpy as np
    import pandas as pd
    import torch

    from worldline_models.response_v2.cases import CaseBook, OutcomeBook
    from worldline_models.response_v2.experiment import reload_model
    from worldline_models.response_v2.fixtures import load_fixture
    from worldline_models.response_v2.forecasts import neural_forecast
    from worldline_models.response_v2.schema import digest
    from worldline_models.response_v2.training import source_hash
    from worldline_models.response_v2.transforms import FittedTransforms

    torch.set_num_threads(1)
    failures, checked_fits, checked_scores, forecast_replays = [], [], [], []
    report = {
        "run": str(run.relative_to(project)),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source_archive_sha256": archive["archive_sha256"],
        "source_files_verified": len(archive["files"]),
        "source_code_hash": source_hash(),
        "scope": "constructed saved-run verification only; no financial fit",
        "optimization_rerun": False,
    }
    fit_paths = sorted(run.rglob("fit_result.json"))
    for fit_path in fit_paths:
        result = read(fit_path)
        checkpoint = fit_path.with_name("last.pt")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert sha(checkpoint) == result["checkpoint_sha256"]
        assert saved["contract_hash"] == digest(saved["contract"]) == result["fit_hash"]
        assert saved["contract"]["code_hash"] == source_hash()
        assert saved["completed_steps"] == result["completed_steps"] == result["planned_steps"]
        assert saved["sampler"]["cursor"] == saved["completed_steps"]
        assert len(saved["records"]) == saved["completed_steps"]
        assert {"python", "numpy", "torch"} <= set(saved["rng"])
        assert saved["optimizer"]["state"] and saved["scheduler"]["kind"] == "constant"
        checked_fits.append({
            "directory": str(fit_path.parent.relative_to(run)),
            "steps": result["completed_steps"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "contract_hash": result["fit_hash"],
        })

    if "e2_capability" in run.name:
        from worldline_models.response_v2.mechanisms import (
            EpisodeCases, analytic_distances, generate_episodes, learned_distances,
        )

        transforms = FittedTransforms.from_dict(read(run / "fit_transforms.json"))
        for world in ("factor_variance", "beta_rotation", "weak_support"):
            data = generate_episodes(512, namespace=61112161, world=world)
            indexes = np.asarray([0, 511])
            subset = replace(
                data, factors=data.factors[indexes], returns=data.returns[indexes],
                before=data.before[indexes], after=data.after[indexes],
                world=tuple(data.world[i] for i in indexes),
            )
            cases = EpisodeCases(subset, transforms)
            original = np.load(run / (world + "_distances.npz"))
            statistics = analytic_distances(subset)
            np.testing.assert_array_equal(statistics["supported"], original["supported"][indexes])
            for label, values in statistics["distances"].items():
                if label == "randomized_state":
                    continue  # Explicit episode-index RNG changes on this subset.
                np.testing.assert_allclose(values, original[label][indexes], rtol=0, atol=1e-12)
            for arm in ("D0", "A1", "A3"):
                model, _ = reload_model(run / "fits" / arm / "last.pt", cases)
                packet, slope = learned_distances(model, cases)
                np.testing.assert_array_equal(packet, original[arm + "_packet"][indexes])
                np.testing.assert_array_equal(slope, original[arm + "_slope"][indexes])
                forecast_replays.append({"arm": arm, "world": world, "episodes": indexes.tolist(),
                                         "packet_and_slope_max_absolute_error": 0.0})
    else:
        manifest = project / (
            "artifacts/research/response_v2/system_fixture_2026-11-12_v1/inputs/fixture_manifest.json"
        )
        _, features, allowed, metadata = load_fixture(manifest)
        transforms = FittedTransforms.from_dict(read(run / "inputs/fit_transforms.json"))
        cases = CaseBook(features, transforms, allowed, formation=metadata["formation_session"])
        for summary_path in sorted(run.rglob("*_summary.json")):
            scores_path = summary_path.with_name(summary_path.name.replace("_summary.json", "_scores.parquet"))
            if not scores_path.exists():
                continue
            summary = read(summary_path)
            joint = summary_path.with_name(summary_path.name.replace("_summary.json", "_joint.parquet"))
            assert sha(scores_path) == summary["scores_sha256"]
            assert sha(joint) == summary["joint_sha256"]
            frame = pd.read_parquet(scores_path)
            assert not frame.year.eq(2021).any()
            group = frame.loc[frame.supported & frame.lead.eq(0) & frame.issuer_fold.eq("fit")]
            score = group.groupby(["horizon", "origin"]).normalized_crps.mean().groupby("horizon").mean().mean()
            assert abs(score - summary["primary_F"]) < 1e-14
            checked_scores.append({"file": str(scores_path.relative_to(run)), "rows": len(frame),
                                   "F": float(score), "sha256": sha(scores_path)})
        for fit_path in fit_paths:
            directory = fit_path.parent
            saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
            extra = saved["contract"].get("extra_computation")
            factory = None
            label = saved["contract"]["config"]["arm"]
            if extra and extra["factory"] == "DirectControl_v1":
                from worldline_models.response_v2.temporal_controls import DirectControl
                label = extra["kind"]
                def factory(kind=label):
                    return DirectControl(cases.transforms, kind)
            elif extra and extra["factory"] == "RepairSystem_v1":
                from worldline_models.response_v2.repairs import RepairSystem
                parent_run = Path(read(run / "repair_plan.json")["parent_run"])
                parent_path = parent_run / "pilot" / extra["parent_arm"] / "seed_61111/last.pt"
                assert sha(parent_path) == extra["parent_checkpoint_sha256"]
                parent = torch.load(parent_path, map_location="cpu", weights_only=False)
                label = extra["parent_arm"] + "_" + extra["kind"].upper()
                def factory(p=parent, kind=extra["kind"]):
                    return RepairSystem(cases.transforms, p, kind)
            model, loaded = (
                reload_model(directory / "last.pt", cases)
                if factory is None
                else reload_model(directory / "last.pt", cases, model_factory=factory)
            )
            for stage in ("select", "stress"):
                frame = pd.read_parquet(directory / "evaluation" / (stage + "_scores.parquet"))
                day = sorted(frame.origin.unique())[0 if stage == "select" else -1]
                origin = cases.features.panel.sessions.index(day)
                for lead in (0, 1):
                    forecast = neural_forecast(model, cases, origin,
                        loaded["contract"]["correlations"], model_hash=loaded["contract_hash"], lead=lead)
                    terminal = np.cumprod(1 + forecast.paths, axis=-1) - 1
                    rows = frame.loc[frame.origin.eq(day) & frame.lead.eq(lead) & frame.supported]
                    error = 0.0
                    for row in rows.itertuples():
                        n = cases.asset_ids.index(row.security_id)
                        draws = terminal[:, n, row.horizon - 1]
                        values = [np.median(draws), np.quantile(draws, .1), np.quantile(draws, .9),
                                  (draws > 0).mean()]
                        expected = [row.median_return, row.lower_80, row.upper_80, row.sign_probability]
                        error = max(error, float(np.max(np.abs(np.asarray(values) - expected))))
                    assert error == 0.0
                    forecast_replays.append({"arm": label, "origin": day, "lead": lead,
                        "compared_asset_horizons": len(rows), "max_absolute_error": error})
        # This is a separate input-only call; the forecast has no OutcomeBook.
        # The archived A4 cold prior can rebuild fit labels. The current source
        # fixes that with checkpointed frozen-prior inference; separately tested.
        original_packet = OutcomeBook.packet
        def forbidden(*args, **kwargs):
            raise AssertionError("Inference opened OutcomeBook")
        OutcomeBook.packet = forbidden
        if fit_paths:
            neural_forecast(model, cases, origin, loaded["contract"]["correlations"],
                            model_hash=loaded["contract_hash"], lead=1, count=8)
        OutcomeBook.packet = original_packet
        report["inference_outcome_store_access"] = False
        report["older_A4_prior_restore_limit"] = "archived computation can reconstruct fit labels; " 
        "current source restores saved prior weights instead, with a separate no-label-access test"
        scenario_manifest = run / "named_replay/scenario_manifest.json"
        if scenario_manifest.exists():
            from worldline_models.response_v2.classical import classical_forecast

            scenario = read(scenario_manifest)
            scenario_file = scenario_manifest.parent / scenario["file"]
            assert sha(scenario_file) == scenario["sha256"]
            stored = np.load(scenario_file, allow_pickle=False)
            receipts = [read(path) for path in scenario_manifest.parent.glob("*.json")
                        if len(path.stem) == 64]
            assert len(receipts) == 3
            day = receipts[0]["case"]["target_start"]
            origin = cases.features.panel.sessions.index(day)
            selected = read(run / "selection.json")["selected_family"]
            assert selected == "RIDGE"
            repeated = classical_forecast(read(run / "classical/model.json"), selected, cases, origin)
            np.testing.assert_array_equal(repeated.paths, stored)
            terminal = np.cumprod(1 + stored, axis=-1) - 1
            for receipt in receipts:
                assert digest({k: v for k, v in receipt.items()
                               if k not in ("receipt_id", "equivalent_value")}) == receipt["receipt_id"]
                case = receipt["case"]
                n = cases.asset_ids.index(case["security_id"])
                draws = terminal[:, n, case["horizon"] - 1]
                expected = np.quantile(draws, [.1, .5, .9])
                np.testing.assert_array_equal(expected, [receipt["lower_return"], receipt["median_return"],
                                                       receipt["upper_return"]])
                assert (draws > 0).mean() == receipt["positive_probability"]
                assert cases.snapshot_hash(origin) == case["snapshot_hash"]
                equivalent = receipt["equivalent_value"]
                reference_price = case["reference_price"]
                for key, value in zip(("lower", "median", "upper"), expected, strict=True):
                    assert equivalent[key] == reference_price * (1 + value)
            assert read(scenario_manifest.parent / "creation_provenance.json")["prospectively_issued"] is False
            report["named_replay"] = {"receipts": 3, "scenario_shape": list(stored.shape),
                                      "scenario_sha256": scenario["sha256"],
                                      "full_panel_max_absolute_error": 0.0,
                                      "prospectively_issued": False}
    report.update(status="passed", failures=failures, checkpoints=checked_fits,
                  score_files=checked_scores, selected_saved_replays=forecast_replays)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"run": run.name, "status": report["status"],
        "checkpoints": len(checked_fits), "score_files": len(checked_scores),
        "selected_replays": len(forecast_replays)}), flush=True)


if __name__ == "__main__":
    main()
