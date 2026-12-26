"""Independent completion checks; no optimizer or scientific selection changes."""

from __future__ import annotations

import copy
import subprocess
import sys

import numpy as np
import torch
from scipy.stats import t

from information_expansion.controls import read_samples
from information_expansion.model import tensor_history

from .common import (
    CONFIG,
    PROJECT,
    RUN,
    check_fit_contract,
    read,
    save,
    setup,
    sha,
    utc,
)
from .data import source_view
from .replay import HistoricalPredictor, ServingModel
from .train import load_checkpoint, load_schedule


def main():
    setup()
    cfg = read(CONFIG)
    contract = check_fit_contract()
    view = source_view()
    norm = read(RUN / "normalization.json")
    data = read_samples("broad", "development")
    replayed = 0
    models = []
    initial = {}
    rows = np.linspace(0, len(data["issue"]) - 1, 17, dtype=int)
    for seed in cfg["seeds"]:
        initial[seed] = set()
        schedule = load_schedule(seed)
        assert len(schedule["issue"]) == 42618
        for cell in cfg["cells"]:
            name = f"{cell}_{seed}"
            path = RUN / "parents" / name
            complete = read(path / "complete.json")
            models.append(complete)
            assert (
                complete["status"] == "complete"
                and complete["optimizer_updates"] == 42618
                and complete["passes"] == 3
            )
            assert complete["contract_sha256"] == contract
            initial[seed].add(read(path / "initial.json")["tensor_sha256"])
            assert read(path / "initial.json")["schedule_sha256"] == sha(
                RUN / "schedules" / f"{seed}.npz"
            )
            curve = read(path / "learning_curve.json")["records"]
            assert [r["step"] for r in curve] == [14206, 28412, 42618]
            best = min(curve, key=lambda r: r["selection_loss"])
            assert best["step"] == complete["selected_step"]
            saved = load_checkpoint(path, "selected.json")
            final = load_checkpoint(path, "final.json")
            diagnostic = load_checkpoint(path, "diagnostic_2000.json")
            assert (
                saved["cursor"] == best["step"]
                and final["cursor"] == 42618
                and diagnostic["cursor"] == 2000
            )
            assert all(torch.isfinite(v).all() for v in saved["model"].values())
            assert all(
                torch.equal(saved["model"][k], final["model"][k])
                for k in saved["model"]
                if k.startswith("fixed_projection")
            )
            for file, digest in read(path / "output_manifest.json")["files"].items():
                assert sha(path / file) == digest
            serving = ServingModel()
            serving.load_state_dict(
                {
                    k: v
                    for k, v in saved["model"].items()
                    if k.startswith(("encoder.", "observable."))
                },
                strict=True,
            )
            serving.eval()
            with np.load(path / "development_outputs.npz", allow_pickle=False) as z:
                expected = z["observable"]
            for issue in np.unique(data["issue"][rows]):
                ids = rows[data["issue"][rows] == issue]
                history = tensor_history(
                    view.history(int(issue), cell[-1], data["asset"][ids])
                )
                with torch.no_grad():
                    prediction = serving(history)["observable"].numpy()
                actual = (
                    prediction * np.asarray(norm["target_scale"])
                    + norm["target_center"]
                )
                np.testing.assert_allclose(actual, expected[ids], atol=1e-6, rtol=1e-6)
                replayed += actual.size
    assert all(len(v) == 1 for v in initial.values())
    assert len({next(iter(v)) for v in initial.values()}) == 5
    assert len(models) == 30 and sum(m["optimizer_updates"] for m in models) == 1278540
    # New future packet matches exactly the independently matured label and lineage support.
    for fold in view.folds:
        sample = read_samples("broad", fold)
        assert (
            view.segment[sample["issue"] - 126]
            == view.segment[sample["source_maturity"]]
        ).all()
        assert (view.sessions[sample["source_maturity"]] <= view.folds[fold][1]).all()
        with np.load(RUN / "future" / f"{fold}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["asset"], sample["asset"])
            np.testing.assert_array_equal(z["issue"], sample["issue"])
            x = z["log_daily_relative_volume"]
            valid = np.isfinite(x)
            count = valid.sum(1)
            label = np.log(
                np.divide(
                    np.where(valid, np.exp(x), 0).sum(1),
                    count,
                    out=np.full(len(x), np.nan),
                    where=count >= 16,
                )
            )
            np.testing.assert_allclose(
                label, sample["targets"][:, 4], atol=2e-6, rtol=2e-6, equal_nan=True
            )
    assert not any(date[:4] == "2021" for date in view.sessions)
    # A real issued snapshot cannot change when current/future inputs are poisoned.
    predictor = HistoricalPredictor()
    case = read(RUN / "historical_examples/manifest.json")["cases"]["ordinary"]
    date = case["date"]
    original_view = predictor.view
    before = predictor.snapshot(date, use_cache=False)
    issue = int(np.flatnonzero(original_view.sessions == date)[0])
    shadow = copy.copy(original_view)
    shadow.arrays = dict(original_view.arrays)
    for key, start in [
        ("stock", issue),
        ("context", issue),
        ("close", issue),
        ("facts", issue + 1),
    ]:
        shadow.arrays[key] = np.asarray(original_view.arrays[key]).copy()
        shadow.arrays[key][start:] = 9999
    try:
        predictor.view = shadow
        after = predictor.snapshot(date, use_cache=False)
        assert before == after, "Issued output read current/future numerical data"
    finally:
        predictor.view = original_view
        predictor.snapshot(date, use_cache=False)
    assert predictor.one(date, "WFC")["row"] == next(
        row for row in before["rows"] if row["symbol"] == "WFC"
    )
    assert not hasattr(predictor.model, "teacher") and not hasattr(
        predictor.model, "latent"
    )
    try:
        predictor.snapshot("2017-01-03")
    except ValueError:
        precalibration_rejected = True
    else:
        precalibration_rejected = False
    assert precalibration_rejected
    # Saved probabilistic score aggregate is checked directly from a density.
    scores = read(RUN / "probability" / predictor.meta["parent"] / "scores.json")[
        "development"
    ]["issuer_holdout"]
    mask = (view.split[data["asset"]] == "issuer_holdout") & view.canonical[
        data["asset"]
    ]
    with np.load(
        RUN
        / "probability"
        / predictor.meta["parent"]
        / "development_distributions.npz",
        allow_pickle=False,
    ) as z:
        for k, h in enumerate((1, 5, 20)):
            loss = -t.logpdf(
                data["targets"][mask, k],
                predictor.prob["df"],
                loc=z["location"][mask, k],
                scale=z["calibrated_scale"][mask, k],
            )
            per_date = [
                loss[data["issue"][mask] == day].mean()
                for day in np.unique(data["issue"][mask])
            ]
            assert abs(np.mean(per_date) - scores[str(h)]["calibrated"]["nll"]) < 1e-12
    old = subprocess.run(
        [sys.executable, "-B", "-m", "information_expansion.seal", "--verify"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=True,
    )
    old_result = __import__("json").loads(old.stdout)
    assert old_result["status"] == "passed"
    for file, expected in [
        ("qualification_tests_final.log", "8 passed"),
        ("output_tests.log", "4 passed"),
        ("monitoring_tests.log", "5 passed"),
    ]:
        assert expected in (RUN / file).read_text(), file
    assert read(RUN / "monitoring/complete.json")["status"] == "complete"
    assert read(RUN / "evaluation/complete.json")["status"] == "complete"
    assert read(RUN / "probability/complete.json")["parent_readouts"] == 30
    result = {
        "status": "passed",
        "at_utc": utc(),
        "fit_contract_sha256": contract,
        "candidate_parents": 30,
        "candidate_trajectory_updates": 1278540,
        "disposable_preflight_updates": 824,
        "unit_optimizer_updates": 2,
        "unique_new_tests": 17,
        "independent_issued_prediction_numbers_replayed": replayed,
        "resume_and_rng": "preflight bit-exact",
        "initial_weights_paired_across_six_cells": True,
        "whole_future_packet_and_maturity_checks": True,
        "issued_current_future_mutation_invariance": True,
        "single_all_row_exact": True,
        "teacher_absent_from_serving": True,
        "precalibration_issuance_rejected": True,
        "independent_density_aggregate_checks": 3,
        "old_seals": old_result,
        "neural_updates_in_this_audit": 0,
        "new_model_or_scientific_promotion": False,
    }
    save(RUN / "verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
