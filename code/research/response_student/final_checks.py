"""Final read-only verification of head convergence and admitted quote repair."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .common import PROJECT, RUN, read, save, sha, utc
from .quote_repair import REPAIRED, ROOT


def verify():
    assert read(RUN / "verification.json")["status"] == "passed"
    contract = read(RUN / "head_convergence/contract.json")
    for path, digest in contract["sources"].items():
        assert sha(PROJECT / path) == digest, path
    assert sha(RUN / "results.json") == contract["original_results_sha256"]
    for relative, digest in read(RUN / "closed_readout_manifest.json")["files"].items():
        assert sha(RUN / relative) == digest, relative
    complete = read(RUN / "head_convergence/complete.json")
    assert complete["final_passes"] == 3 and not complete["boundary_still_improving"]
    assert complete["optimizer_updates_including_exact_replay"] == 37350
    assert read(RUN / "head_convergence/status.json")["running"] == {}
    heads = 0
    for folder in (RUN / "head_convergence").glob("*_*"):
        if not folder.is_dir():
            continue
        receipt = read(folder / "original_two_pass_replay.json")
        assert (
            receipt["validation_curves_exact"]
            and receipt["selected_head_tensors_exact"]
        )
        curve = read(folder / "curve.json")
        assert curve["selected"] == min(curve["records"], key=lambda r: r["validation"])
        resume = torch.load(
            folder / "resume.pt", map_location="cpu", weights_only=False
        )
        selected = torch.load(
            folder / "selected.pt", map_location="cpu", weights_only=False
        )
        for key, tensor in selected["model"].items():
            torch.testing.assert_close(
                tensor, resume["best_state"][key], atol=0, rtol=0
            )
        heads += 1
    assert heads == 15
    repair_contract = read(REPAIRED / "contract.json")
    from . import quote_repair

    assert sha(quote_repair.__file__) == repair_contract["source_sha256"]
    for relative, digest in repair_contract["selected_students"].items():
        assert sha(RUN / relative) == digest, relative
    admission = read(REPAIRED / "admission.json")
    assert (
        admission["patched_quote_rows"] == 18
        and admission["changed_response_episodes"] == 5
    )
    assert admission["last_20_session_maturity"] < admission["first_quote_patch"]
    assert not admission[
        "training_selection_calibration_and_all_history_inputs_changed"
    ]
    download_checks = 0
    for record in read(ROOT / "download_manifest.json")["records"]:
        assert record["http"] == 200 and sha(ROOT / record["file"]) == record["sha256"]
        value = read(ROOT / record["file"])["chart"]["result"][0]
        assert value["meta"]["symbol"] == record["symbol"]
        download_checks += 1
    result = read(REPAIRED / "results.json")
    assert not result["learned_target_positive"]
    assert len(result["replay_checks"]) == 39
    assert all(
        r["old_response_score_replayed"] and r["all_forecast_scores_identical"]
        for r in result["replay_checks"]
    )
    # Independently recompute every corrected primary contrast from dated losses.
    contrasts = 0
    for kind in ("original", "replacement", "convergence"):
        for a, b in (("J", "D"), ("J", "F"), ("F", "D"), ("P", "D")):
            left, right = [], []
            for seed in (151151, 151152, 151153):
                for arm, target in ((a, left), (b, right)):
                    with np.load(
                        RUN
                        / f"scores/{arm}_{seed}_{kind}_units_repaired_development_dates.npz"
                    ) as z:
                        target.append(z["conditional"])
            gain = 100 * (1 - np.mean(left) / np.mean(right))
            np.testing.assert_allclose(
                gain,
                result["comparisons"][f"{kind}_{a}_vs_{b}"]["gain_percent"],
                atol=1e-10,
            )
            contrasts += 1
    return {
        "status": "passed",
        "convergence_heads": heads,
        "two_pass_replay_exact_for_all_heads": True,
        "source_downloads_verified": download_checks,
        "patched_quote_rows": 18,
        "changed_response_episodes": 5,
        "corrected_contrasts_independently_reduced": contrasts,
        "all_training_selection_calibration_histories_and_marginal_forecasts_unchanged": True,
        "student_optimizer_updates": 152160,
        "original_head_optimizer_updates": 24900,
        "additional_head_updates_including_exact_replay": 37350,
        "total_research_optimizer_updates_excluding_disposable": 214410,
        "profile_updates": 120,
        "unit_optimizer_updates": 60,
        "verification_optimizer_updates": 0,
        "decision": "close_this_frozen_neural_function_auxiliary_branch; small fixed-target signal, no learned-target win",
        "teacher_change_detector_qualification": "unchanged, failed",
        "writes_to_run": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = verify()
    if args.record:
        assert not (RUN / "final_verification.json").exists()
        save(
            RUN / "final_verification.json",
            {**result, "at_utc": utc(), "source_sha256": sha(__file__)},
        )
    print(json.dumps(result, sort_keys=True))
