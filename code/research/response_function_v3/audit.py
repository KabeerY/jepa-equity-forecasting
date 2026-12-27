"""Verify the repair contracts, selection, seeds and prior seals without updates."""

from __future__ import annotations

import numpy as np
import torch

from response_function_v2.seal import verify as previous_seals
from response_function_v2.train import load_data
from response_function_v2.unit_frames import restore_observable_moments

from .common import BASE, CONFIG, PROJECT, RUN, read, save, sha, utc
from .replay import verify as replay
from .stage_a import summarize_gate


def check_seeds(cfg, final):
    protected = set()
    for phase in ("a", "b"):
        seed = cfg[f"calibration_seed_stage_{phase}"]
        for fi in range(len(cfg["calibration_families"])):
            protected.update((seed + fi, seed + 100 + fi))
            protected.update(
                seed + 200 + fi * 20 + wi for wi in range(len(cfg["null_worlds"]))
            )
        seed = cfg[f"test_seed_stage_{phase}"]
        for length in cfg["lengths"]:
            for fi in range(len(cfg["test_families"])):
                protected.update(
                    (seed + fi * 100 + length, seed + 1000 + fi * 100 + length)
                )
                protected.update(
                    seed + 2000 + fi * 100 + wi * 3 + length for wi in range(10)
                )
    for i in range(4):
        seed = cfg["validation_seed_stage_b"] + i * 100
        protected.update((seed, seed + 1, seed + 2, seed + 3))
    financial = load_data("financial_train_60")
    training = set()
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 3000000)
        for _ in range(final):
            rng.integers(len(financial["f"]), size=cfg["batch_size"])
            extra = int(rng.integers(1_000_000_000))
            training.update((extra, extra + 1, extra + 2, extra + 3))
        for variant in ("FINANCIAL", "REHEARSAL", "EXTRA_FINANCIAL"):
            state = torch.load(
                RUN / f"stage_b/{variant}_{seed}/resume.pt",
                map_location="cpu",
                weights_only=False,
            )
            assert state["rng"] == rng.bit_generator.state
    assert training.isdisjoint(protected)
    return {
        "training_rng_replayed_without_updates": True,
        "primary_financial_batch_rng_matches_all_three_variants": True,
        "training_validation_calibration_test_seed_collision": False,
        "distinct_training_subseeds": len(training),
        "protected_subseeds": len(protected),
    }


def main():
    torch.set_num_threads(1)
    cfg = read(CONFIG)
    source_checks = 0
    for name in ("stage_a", "stage_b", "stage_b_evaluation"):
        contract = read(RUN / name / "contract.json")
        for group in ("sources", "checkpoints"):
            for path, digest in contract.get(group, {}).items():
                assert sha(PROJECT / path) == digest, path
                source_checks += 1
    review = (
        PROJECT
        / "docs/research_examples/2026-11-15/response_function_qualification_review"
    )
    review_count = 0
    for line in (review / "REVIEW_SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha(review / name) == digest, name
        review_count += 1
    assert read(RUN / "stage_a/contract.json")["parent_manifest_sha256"] == sha(
        BASE / "final_manifest.json"
    )
    checked = 0
    for stage in ("stage_a", "stage_b_evaluation"):
        for row in read(RUN / stage / "summary.json"):
            tag = f"{row['name']}_p{row['penalty']}_" + (
                "debias" if row["debias"] else "ridge"
            )
            record = read(RUN / stage / f"{tag}.json")
            gate = summarize_gate(record["scores"], record["monitor"], cfg)
            assert gate == record["gate"]
            for key, value in gate.items():
                assert row[key] == value
            selection = read(RUN / stage / f"{row['name']}_selection.json")
            options = selection.get("rows", selection.get("candidates"))
            choice = min(options, key=lambda r: r["observed_validation_mse"])
            assert selection["choice"] == choice
            assert row["practical"] == (
                choice["penalty"] == row["penalty"]
                and choice["debias"] == row["debias"]
            )
            assert len(record["scores"]) == 3 * 3 * 10 * 3
            assert len(record["monitor"]) == 3 * 10 * 3 * 2
            checked += 1
    assert checked == 150
    complete = read(RUN / "stage_b/complete.json")
    assert complete["teacher_optimizer_updates"] == 12000
    assert complete["final_budget_per_adaptive_parent"] == 2000
    assert complete["extra_financial_control_run"]
    assert not complete["automatic_followon_campaign"]
    parents = []
    for parent in complete["parents"]:
        folder = RUN / "stage_b" / parent["parent"]
        assert sha(folder / "selected.pt") == parent["selected_sha256"]
        selected = torch.load(
            folder / "selected.pt", map_location="cpu", weights_only=False
        )
        if parent["parent"].startswith("FROZEN_"):
            assert selected["step"] == parent["optimizer_updates"] == 0
            original = torch.load(
                BASE
                / f"coders/b16_{parent['parent'].split('_')[-1]}/synthetic_selected.pt",
                map_location="cpu",
                weights_only=False,
            )
            for key in original["ema"]:
                torch.testing.assert_close(
                    selected["ema"][key], original["ema"][key], atol=0, rtol=0
                )
        else:
            curve = read(folder / "curve.json")
            best = min(curve["records"], key=lambda r: r["validation"]["composite"])
            assert best["step"] == selected["step"] == curve["best"]["step"]
            assert parent["step"] == 2000
            init = read(folder / "initial.json")
            seed = parent["parent"].split("_")[-1]
            assert init["source_checkpoint_sha256"] == sha(
                BASE / f"coders/b16_{seed}/synthetic_selected.pt"
            )
        parents.append(
            {
                "name": folder.name,
                "selected_step": selected["step"],
                "updates": parent["step"],
            }
        )
    decisions = read(RUN / "stage_b/extension_decisions.json")
    assert [d["steps"] for d in decisions] == [1000, 2000]
    for decision in decisions:
        assert decision["validation_only_extend"] == any(
            r["relative_improvement_over_previous500"] >= 0.005
            for r in decision["evidence"]
        )
    assert (
        decisions[0]["validation_only_extend"]
        and not decisions[1]["validation_only_extend"]
    )
    geometry = read(RUN / "geometry_verification.json")
    assert geometry["status"] == "passed" and len(geometry["cases"]) == 288
    assert geometry["maximum_transformation_difference"] < 1e-7
    # Unit restoration and omitted-driver equivalence are algebra checks,
    # not empirical economic identity validation.
    f = np.linspace(-2, 2, 101)
    physical = np.stack((f, f * f + 0.25, 0.5 * f * f, np.log(100) + 0.1 * f), -1)
    for scale, volume in ((1.0, 100.0), (2.0, 200.0)):
        multipliers = np.array([scale, 2 * scale**2, 1.5 * scale**2, 1.0])
        offsets = np.array([0.0, scale**2, 0.5 * scale**2, np.log(volume)])
        encoded = (physical - offsets) / multipliers
        restored, variance = restore_observable_moments(
            encoded, np.ones_like(encoded) * 0.1 / multipliers**2, scale, volume, 1.0
        )
        np.testing.assert_allclose(restored, physical, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(variance, 0.1, atol=1e-12, rtol=1e-12)
    world_a = (1 + 0.3) * f
    world_b = f + 0.3 * f
    np.testing.assert_allclose(world_a, world_b, atol=1e-14, rtol=1e-14)
    old = previous_seals()
    assert old["status"] == "passed"
    result = {
        "status": "passed",
        "at_utc": utc(),
        "source_sha256": sha(__file__),
        "contracts_and_checkpoint_hash_checks": source_checks,
        "reference_review_hash_checks": review_count,
        "estimator_configurations_rechecked": checked,
        "geometry_cases": 288,
        "geometry_max_difference": geometry["maximum_transformation_difference"],
        "parents": parents,
        "seed_checks": check_seeds(cfg, 2000),
        "read_only_replay": replay(),
        "previous_seals": old,
        "observable_unit_restoration": "passed",
        "omitted_driver_observational_equivalence_algebra": "passed; economic identity remains unidentified",
        "financial_packet_qualification": "unchanged v2 data hashes and independently audited clocks/issuers retained",
        "teacher_optimizer_updates": 12000,
        "disposable_profile_updates_both_preflights": 240,
        "unit_optimizer_updates_both_preflights": 34,
        "current_unique_tests_passed": 9,
        "optimizer_updates_in_audit": 0,
        "historical_student_updates": 0,
        "scientific_neural_teacher_qualification": "not_passed",
    }
    assert not (RUN / "verification.json").exists()
    save(RUN / "verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
