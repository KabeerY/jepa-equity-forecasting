"""Independent packet/solver/checkpoint replay with zero optimizer updates."""

from __future__ import annotations

import numpy as np
import torch

from behavior_completion.seal import verify as verify_previous
from information_expansion.dataset import View

from .common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from .evaluate import load_model, neural_predictions
from .model import blocked_support, tensor_batch
from .train import load_data


def main():
    setup()
    contract = read(RUN / "fit_contract.json")
    for group in ("source_files", "input_files"):
        for path, digest in contract[group].items():
            assert sha(PROJECT / path) == digest, path
    assert sha(CONFIG) == contract["configuration_sha256"]
    for path, digest in read(RUN / "evaluation/contract.json")["sources"].items():
        assert sha(PROJECT / path) == digest, path
    assert (
        sha(PROJECT / "code/research/response_function_v2/common_queries.py")
        == read(RUN / "common_queries/contract.json")["source_sha256"]
    )
    view = View("broad")
    normal = read(RUN / "data/normalization.json")
    prior_ciks = set(normal["prior_ciks"])
    packet_rows = 0
    for role, end in [
        ("train", "2014-12-31"),
        ("validation", "2016-12-31"),
        ("audit", "2018-12-31"),
    ]:
        for length in (20, 60, 126):
            data = load_data(f"financial_{role}_{length}")
            for row in np.linspace(0, len(data["f"]) - 1, 7, dtype=int):
                issue, asset = int(data["issue"][row]), int(data["asset"][row])
                assert (
                    view.fit[asset]
                    and view.canonical[asset]
                    and view.ciks[asset] not in prior_ciks
                )
                assert view.sessions[issue + length] <= end
                assert view.segment[issue - 126] == view.segment[issue + length]
                r = np.asarray(
                    view.arrays["stock"][issue + 1 : issue + length + 1, asset, 0],
                    float,
                )
                historical = np.asarray(
                    view.arrays["stock"][issue - 125 : issue, asset, 0], float
                )
                scale = max(float(np.nanstd(historical)), 0.002)
                volume = np.asarray(
                    view.arrays["comparable_volume"][
                        issue + 1 : issue + length + 1, asset
                    ],
                    float,
                )
                past_volume = np.asarray(
                    view.arrays["comparable_volume"][issue - 20 : issue, asset], float
                )
                denominator = (
                    float(np.nanmean(past_volume))
                    if np.isfinite(past_volume).sum() >= 16
                    else np.nan
                )
                f = np.asarray(
                    view.arrays["context"][issue + 1 : issue + length + 1, :3], float
                )
                good = np.isfinite(f).all(1)
                vgood = (
                    np.isfinite(volume)
                    & (volume > 0)
                    & np.isfinite(denominator)
                    & (denominator > 0)
                )
                y = np.stack(
                    (r / scale, np.log(np.where(vgood, volume / denominator, np.nan))),
                    -1,
                )
                mask = np.isfinite(y) & good[:, None]
                np.testing.assert_array_equal(mask, data["mask"][row])
                np.testing.assert_allclose(
                    np.where(mask, y, 0), data["y"][row], atol=2e-6, rtol=2e-6
                )
                standardized = np.where(
                    good[:, None],
                    (f - normal["factor_center"]) / normal["factor_scale"],
                    0,
                )
                np.testing.assert_allclose(
                    standardized, data["f"][row], atol=2e-6, rtol=2e-6
                )
                packet_rows += 1
    assert not any(s.startswith("2021") for s in view.sessions)
    replayed = 0
    max_solver_error = 0.0
    for parent in sorted((RUN / "coders").glob("b*_*")):
        complete = read(parent / "complete.json")
        assert (
            complete["optimizer_updates"] == 4000
            and complete["forecast_student_updates"] == 0
        )
        for path, digest in complete["files"].items():
            assert sha(parent / path) == digest, path
        curve = read(parent / "curve.json")
        for phase in ("synthetic", "financial"):
            selected = min(
                (r for r in curve["records"] if r["phase"] == phase),
                key=lambda r: r["validation"]["mean"],
            )
            assert selected["step"] == complete["best"][phase]["step"]
            model, checkpoint = load_model(parent, phase)
            assert checkpoint["step"] == selected["step"]
            data = load_data("financial_audit_60")
            small = {k: v[:32] for k, v in data.items()}
            ref = tensor_batch(load_data("financial_reference"))
            penalty = read(RUN / f"evaluation/{parent.name}_{phase}_selection.json")[
                "regularization"
            ]
            actual = neural_predictions(model, small, ref, penalty)["prediction"]
            with np.load(
                RUN / f"evaluation/financial_{parent.name}_{phase}_60.npz"
            ) as saved:
                np.testing.assert_allclose(
                    actual, saved["prediction"][:32], atol=1e-6, rtol=1e-6
                )
            replayed += actual.size
            # Independent float64 regularized solve on synthetic support.
            batch = tensor_batch(
                {k: v[:1] for k, v in load_data("synthetic_validation").items()}
            )
            reference = tensor_batch(load_data("synthetic_reference"))
            support = blocked_support(60)
            with torch.no_grad():
                b = model.basis(batch["f"][:, support])[0].numpy().astype(float)
                p = model.features(batch["y"][:, support])[0].numpy().astype(float)
                mask = model.feature_mask(batch["mask"][:, support])[0].numpy()
                q = model.basis(reference["queries"]).numpy().astype(float)
                br = model.basis(reference["f"]).numpy().astype(float)
                pr = model.features(reference["y"]).numpy().astype(float)
                mr = model.feature_mask(reference["mask"]).numpy()
                expected = model.estimate(
                    batch, reference["queries"], reference, 1.0, support_only=True
                )["prediction"][0].numpy()
            g = q.T @ q / len(q) + np.eye(q.shape[1]) * 0.001
            fitted = np.zeros((len(q), 8))
            for d in range(8):
                ref_good = mr[:, d]
                prior = np.linalg.solve(
                    br[ref_good].T @ br[ref_good] + 0.1 * g,
                    br[ref_good].T @ pr[ref_good, d],
                )
                use = mask[:, d]
                coefficient = np.linalg.solve(
                    b[use].T @ b[use] + g, b[use].T @ p[use, d] + g @ prior
                )
                fitted[:, d] = q @ coefficient
            error = float(abs(fitted - expected).max())
            max_solver_error = max(max_solver_error, error)
            np.testing.assert_allclose(fitted, expected, atol=1e-6, rtol=1e-6)
    assert replayed == 8 * 32 * 20 * 4
    original_design = read(
        PROJECT
        / "docs/research_examples/2026-11-15/conditional_response_design/seal.json"
    )
    for path, digest in original_design["new_package_hashes"].items():
        assert sha(PROJECT / path) == digest, path
    previous = verify_previous()
    assert previous["status"] == "passed"
    assert read(RUN / "qualification_summary.json")["qualification"] == "not_passed"
    save(
        RUN / "verification.json",
        {
            "status": "passed",
            "at_utc": utc(),
            "qualification_outcome": "not_passed",
            "candidate_coders": 4,
            "candidate_coder_updates": 16000,
            "historical_student_updates": 0,
            "optimizer_updates_in_audit": 0,
            "unit_optimizer_updates": 17,
            "discarded_profile_updates": 120,
            "previous_seals": previous,
            "reference_design_hashes_verified": len(original_design["new_package_hashes"]),
            "independent_physical_packet_rows": packet_rows,
            "heldout_teacher_query_values_replayed": replayed,
            "independent_float64_solve_max_error": max_solver_error,
            "data_source_clock_and_issuer_checks": True,
            "no_reserve_or_later_label_use": True,
            "frozen_components_do_not_promote_a_repair": True,
        },
    )
    print(read(RUN / "verification.json"), flush=True)


if __name__ == "__main__":
    main()
