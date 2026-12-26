"""Independent review: saved scores, sampler exposure and forward/gradient fixtures.

No optimizer steps, source requests, financial fitting or mutations of sealed files.
The neural checks use freshly initialized weights on fit-only inputs. They are
computation checks, not estimates of trained performance.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from information_expansion.common import RUN
from information_expansion.controls import date_mean, read_samples
from information_expansion.dataset import TARGETS, View
from information_expansion.model import MatchedModel, future_history, leave_issuer_out
from information_expansion.profile import batches, make_batch, norm_targets


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def saved_scores(view):
    data = read_samples("broad", "development")
    selected = (view.split[data["asset"]] == "issuer_holdout") & view.canonical[
        data["asset"]
    ]
    with np.load(RUN / "broad/development_control_predictions.npz") as store:
        predictions = {k: store[k] for k in store.files}
    result = {}
    for k, target in enumerate(TARGETS):
        scores = {}
        for name in (
            "PHYSICAL_CARRY",
            "C_ridge",
            "R_ridge",
            "C_tree",
            "C_PLUS_R_MASKS_tree",
            "R_tree",
        ):
            errors = (predictions[name][:, k] - data["targets"][:, k]) ** 2
            scores[name] = date_mean(errors[selected], data["issue"][selected])
        result[target] = {
            "raw_equal_date_mse": scores,
            "R_tree_improvement_percent_over_C_tree": 100
            * (1 - scores["R_tree"] / scores["C_tree"]),
            "R_tree_improvement_percent_over_carry": 100
            * (1 - scores["R_tree"] / scores["PHYSICAL_CARRY"]),
        }
    paired = json.loads((RUN / "broad/paired_controls.json").read_text())
    reference = paired["development"]["issuer_holdout"]["C_tree__vs__R_tree"]
    for target, values in result.items():
        assert (
            abs(
                values["R_tree_improvement_percent_over_C_tree"] / 100
                - reference[target]["relative_loss_reduction_b_over_a"]
            )
            < 1e-12
        )
    return {
        "scope": "Previously inspected later issuer holdout; no new fit or selection.",
        "issuer_count": len(set(view.ciks[data["asset"][selected]])),
        "dates": len(set(data["issue"][selected])),
        "scores": result,
        "comparators": "Activity carry is log relative activity zero. Risk carry is trailing sample standard deviation versus future RMS; stronger risk baselines are still needed. Beta scores here use all level-support rows, distinct from observed-prior change support.",
    }


def sampler_review(view, data):
    eligible = (
        view.fit[data["asset"]]
        & view.canonical[data["asset"]]
        & (np.isfinite(data["future_returns"]).sum(1) >= 16)
    )
    rows = int(eligible.sum())
    result = {}
    for seed in range(141141, 141146):
        schedule = batches(view, data, 2000, seed=seed)
        scored = np.concatenate([pool[:8] for _, pool in schedule])
        pooled = np.concatenate([pool for _, pool in schedule])
        result[str(seed)] = {
            "scored_draws": len(scored),
            "unique_scored_rows": len(np.unique(scored)),
            "unique_scored_fraction": len(np.unique(scored)) / rows,
            "unique_future_pool_rows": len(np.unique(pooled)),
            "unique_scored_dates": len(np.unique(data["issue"][scored])),
        }
    return {
        "eligible_fit_rows": rows,
        "fit_dates": len(np.unique(data["issue"][eligible])),
        "mean_supervised_passes_per_parent": 16000 / rows,
        "per_seed": result,
        "qualification": "Overlapping history windows and conditioning expose more source observations; these counts measure scored issuer-date target examples, not unique raw bars or independent observations.",
    }


def normalization_review(view, data):
    torch.manual_seed(141141)
    model = MatchedModel()
    target, condition = [], []
    with torch.no_grad():
        for _, rows in batches(view, data, 128, seed=141141):
            u = model.teacher(
                future_history(data["future_returns"][rows], view.normalization)
            )
            c, _ = leave_issuer_out(u, torch.arange(len(rows)))
            target.append(u.numpy())
            condition.append(c.numpy())
    result = {}
    for name, values in (("target", target), ("condition", condition)):
        x = np.stack(values).astype(np.float64)
        within = float(x.var(1).mean())
        between = float(x.mean(1).var(0).mean())
        total = float(x.reshape(-1, 64).var(0).mean())
        assert abs(total - within - between) < 1e-12
        result[name] = {
            "within_date_variance_estimated_by_current_update": within,
            "between_date_variance_of_mean": between,
            "total_trace_variance": total,
            "total_over_within": total / within,
        }
    # Exercise the actual after_step statistics update on a disposable constant
    # encoder, avoiding any optimizer or neural parameter update. All variation
    # is in the common signal across dates; there is none within a date.
    empty = MatchedModel()
    empty.encoder = torch.nn.Identity()
    empty.teacher = torch.nn.Identity()
    mean = np.zeros(64)
    second = np.ones(64)
    for step in range(2000):
        sample = torch.full((32, 64), float((-1) ** step))
        empty.after_step({"future_targets": sample, "future_conditions": sample})
        mean = 0.95 * mean + 0.05 * sample.numpy().mean(0)
        second = 0.95 * second + 0.05 * sample.numpy().__pow__(2).mean(0)
    correct = float((second - mean**2).mean())
    existing = float(empty.condition_var)
    assert existing < 1.01e-5 and correct > 0.99
    result["common_signal_fixture"] = {
        "current_stored_condition_variance": existing,
        "pooled_exponentially_weighted_variance": correct,
        "scale_ratio": float(np.sqrt(correct / existing)),
        "neural_parameter_updates": 0,
    }
    result["scope"] = (
        "Structural normalization check. The real-input measurements use initial random weights and 128 fit-only batches, not a trained checkpoint. This does not estimate a forecast improvement from the correction."
    )
    return result


def gradient_and_target_review(view, data):
    torch.manual_seed(141141)
    model = MatchedModel()
    center, scale = norm_targets(view, data)
    sample = batches(view, data, 1, seed=141141)[0]
    args = list(make_batch(view, data, sample, "R", center, scale, "cpu"))
    original = model.serve(args[0])
    # Same future returns; twice the future volume, so the activity target shifts
    # by log(2). The current future view has no activity channel.
    shifted = list(args)
    shifted[2] = args[2].clone()
    shifted[2][:, 4] += np.log(2) / scale[4]
    _, a = model.training_loss(*args, auxiliary="jepa", aux_weight=0.25)
    _, b = model.training_loss(*shifted, auxiliary="jepa", aux_weight=0.25)
    assert torch.equal(a["future_targets"], b["future_targets"])
    assert torch.equal(a["latent_loss"], b["latent_loss"])
    assert not torch.equal(a["observable_loss"], b["observable_loss"])
    future_returns = torch.tensor(
        data["future_returns"][sample[1]], dtype=torch.float32, requires_grad=True
    )
    args[1] = future_history(future_returns, view.normalization)
    loss, stats = model.training_loss(*args, auxiliary="jepa", aux_weight=0.25)
    loss.backward()
    encoder_grad = float(
        sum(
            p.grad.square().sum()
            for p in model.encoder.parameters()
            if p.grad is not None
        ).sqrt()
    )
    assert encoder_grad > 0
    assert future_returns.grad is None
    assert all(p.grad is None for p in model.teacher.parameters())
    changed = copy.deepcopy(model)
    with torch.no_grad():
        for branch in (
            changed.teacher,
            changed.condition_projector,
            changed.observable_loading,
            changed.latent,
            changed.latent_loading,
        ):
            for parameter in branch.parameters():
                parameter.fill_(1000)
        changed.target_mean.fill_(1000)
        changed.condition_mean.fill_(1000)
        after = changed.serve(args[0])
    assert all(torch.equal(original[key], after[key]) for key in original)
    # Current model has no cross-company operation at issue-time inference.
    single_history = {
        k: (v[:1] if v.ndim > 0 and v.shape[0] == len(sample[1]) else v)
        for k, v in args[0].items()
    }
    with torch.no_grad():
        single = model.serve(single_history)
    error = float(
        (single["observable"][0] - original["observable"][0]).detach().abs().max()
    )
    assert error < 1e-5
    return {
        "future_volume_doubling_teacher_difference": 0.0,
        "future_volume_doubling_latent_loss_difference": 0.0,
        "observable_loss_changes_for_activity": True,
        "history_encoder_gradient_norm": encoder_grad,
        "teacher_and_future_input_gradients_absent": True,
        "auxiliary_parameter_perturbation_serving_difference": 0.0,
        "single_vs_batched_max_absolute_difference": error,
        "optimizer_steps": 0,
        "scope": "Forward/backward checks at initialization; no fitted model. Invariance of the latent target means activity receives no direct future-view JEPA supervision; indirect transfer via correlated returns remains possible.",
    }


def main():
    torch.set_num_threads(1)
    view = View("broad")
    view.normalization = json.loads((view.path / "normalization.json").read_text())
    data = read_samples("broad", "fit")
    output = {
        "status": "independent_review_complete",
        "neural_optimizer_updates": 0,
        "scores": saved_scores(view),
        "sampler": sampler_review(view, data),
        "normalization": normalization_review(view, data),
        "gradient_and_target": gradient_and_target_review(view, data),
        "evidence_hashes": {
            "preparation_seal": sha(RUN / "final_manifest.json"),
            "model_source": sha(ROOT / "code/research/information_expansion/model.py"),
            "campaign_source": sha(
                ROOT / "code/research/information_expansion/campaign.py"
            ),
            "review_source": sha(__file__),
        },
    }
    (HERE / "audit.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "status": output["status"],
                "neural_optimizer_updates": 0,
                "sampler": output["sampler"],
                "normalization": output["normalization"],
                "gradient_and_target": output["gradient_and_target"],
            }
        )
    )


if __name__ == "__main__":
    main()
