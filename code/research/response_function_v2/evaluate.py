"""Disjoint-query teacher evaluation. Every audit case and control is retained."""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import t as student_t

from .common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from .controls import obs, obs_mask, predict
from .model import FunctionCoder, blocked_support, tensor_batch
from .synthetic import TRAIN_FAMILIES, UNSEEN_FAMILIES, episodes
from .train import load_data, validate


METHODS = ("POOLED", "QUADRATIC", "RANDOM16", "KERNEL", "TREE")


def scoring_contract():
    sources = [
        __file__,
        PROJECT / "code/research/response_function_v2/controls.py",
        PROJECT
        / "docs/proposals/2026-11-15-response-function-qualification/SCORING.md",
    ]
    path = RUN / "evaluation/contract.json"
    value = {
        "sources": {
            str(__import__("pathlib").Path(p).relative_to(PROJECT)): sha(p)
            for p in sources
        },
        "later_scores_select_nothing": True,
        "historical_student_updates": 0,
    }
    if path.exists():
        assert read(path) == value
    else:
        save(path, value)


def reduce_errors(prediction, target, mask):
    error = (prediction - target) ** 2
    count = mask.sum((0, 1))
    per_coordinate = np.divide(
        (error * mask).sum((0, 1)), count, out=np.full(4, np.nan), where=count > 0
    )
    per_episode_count = mask.sum(1)
    per_episode = np.divide(
        (error * mask).sum(1),
        per_episode_count,
        out=np.full(per_episode_count.shape, np.nan),
        where=per_episode_count > 0,
    )
    return per_coordinate, np.nanmean(per_episode, 1)


@torch.no_grad()
def neural_predictions(model, data, reference, penalty, query_kind="observed"):
    outputs = {
        k: []
        for k in (
            "prediction",
            "mean_variance",
            "outcome_noise",
            "supported",
            "prior_fraction",
        )
    }
    for start in range(0, len(data["f"]), 32):
        batch = tensor_batch(
            {
                k: v[start : start + 32]
                for k, v in data.items()
                if k in ("f", "y", "mask")
            }
        )
        support = blocked_support(batch["f"].shape[1])
        queries = (
            batch["f"][:, ~support]
            if query_kind == "observed"
            else reference["queries"]
        )
        result = model.estimate(batch, queries, reference, penalty, support_only=True)
        for key in outputs:
            outputs[key].append(result[key][..., :4].numpy())
    return {k: np.concatenate(v) for k, v in outputs.items()}


def control_predictions(data, reference, method, penalty, query_kind="observed"):
    support = blocked_support(data["f"].shape[1]).numpy()
    output = []
    for i in range(len(data["f"])):
        query = (
            data["f"][i, ~support] if query_kind == "observed" else reference["queries"]
        )
        output.append(
            predict(
                data["f"][i, support],
                data["y"][i, support],
                data["mask"][i, support],
                query,
                method,
                reference,
                penalty,
            )
        )
    return np.asarray(output)


def metrics(prediction, data, uncertainty=None):
    support = blocked_support(data["f"].shape[1]).numpy()
    target = obs(data["y"][:, ~support])
    mask = obs_mask(data["mask"][:, ~support])
    coordinate, per_episode = reduce_errors(prediction, target, mask)
    result = {
        "observed_query_mse": float(np.nanmean(coordinate)),
        "observed_coordinate_mse": coordinate,
        "episodes": len(prediction),
        "query_observations": mask.sum((0, 1)),
    }
    if "truth" in data:
        truth = data["truth"][:, ~support]
        coordinate, _ = reduce_errors(prediction, truth, mask)
        result["conditional_mean_mse"] = float(np.nanmean(coordinate))
        result["conditional_mean_coordinate_mse"] = coordinate
        if uncertainty is not None:
            degrees = max(1, int(support.sum() + 4) // 5 - 1)
            width = student_t.ppf(0.9, degrees) * np.sqrt(
                np.maximum(uncertainty["mean_variance"], 0)
            )
            covered = np.abs(prediction - truth) <= width
            valid = mask & uncertainty["supported"]
            result["mean_coverage80_all_queries"] = float(
                (covered & mask).sum() / max(mask.sum(), 1)
            )
            result["mean_coverage80_supported"] = float(
                (covered & valid).sum() / max(valid.sum(), 1)
            )
            result["mean_coverage80_by_coordinate_supported"] = (covered & valid).sum(
                (0, 1)
            ) / np.maximum(valid.sum((0, 1)), 1)
    if uncertainty is not None:
        result["supported_query_fraction"] = float(
            (uncertainty["supported"] & mask).sum() / max(mask.sum(), 1)
        )
        result["prior_fraction_mean"] = float(uncertainty["prior_fraction"].mean())
        result["mean_estimation_variance"] = uncertainty["mean_variance"].mean((0, 1))
        result["mean_outcome_noise"] = uncertainty["outcome_noise"].mean((0, 1))
    return result, per_episode


def select_control_penalties(data, reference):
    selected = {}
    rows = []
    for method in METHODS:
        for penalty in (1.0,) if method in ("POOLED", "TREE") else (0.1, 1.0, 10.0):
            p = control_predictions(data, reference, method, penalty)
            value = metrics(p, data)[0]["observed_query_mse"]
            rows.append({"method": method, "penalty": penalty, "validation": value})
        selected[method] = min(
            (r for r in rows if r["method"] == method), key=lambda r: r["validation"]
        )["penalty"]
    return selected, rows


@torch.no_grad()
def codec_health(model, data):
    mask = data["mask"].all(-1)
    values = data["y"][mask]
    if len(values) > 10000:
        values = values[np.linspace(0, len(values) - 1, 10000, dtype=int)]
    y = torch.as_tensor(values, dtype=torch.float64)
    z = model.response(y.clamp(-8, 8))
    decoded = model.decoder(z).numpy()
    target = obs(values)
    r2 = 1 - np.mean((decoded - target) ** 2, 0) / np.maximum(target.var(0), 1e-12)
    eig = np.maximum(np.linalg.eigvalsh(np.cov(z.numpy().T)), 0)
    probabilities = eig / max(eig.sum(), 1e-12)
    rank = np.exp(-(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum())
    return {
        "learned_coordinate_std": z.std(0).numpy(),
        "effective_rank": rank,
        "observable_codec_r2": r2,
        "examples": len(values),
    }


def load_model(parent, phase):
    cfg = read(CONFIG)
    model = FunctionCoder(int(parent.name.split("_")[0][1:]), cfg["hidden_width"])
    saved = torch.load(
        parent / f"{phase}_selected.pt", weights_only=False, map_location="cpu"
    )
    model.load_state_dict(saved["ema"])
    model.eval()
    return model, saved


def main():
    setup()
    scoring_contract()
    cfg = read(CONFIG)
    directory = RUN / "evaluation"
    directory.mkdir(exist_ok=True)
    started = time.monotonic()
    reference_np = {
        phase: load_data(f"{phase}_reference") for phase in ("synthetic", "financial")
    }
    reference = {phase: tensor_batch(v) for phase, v in reference_np.items()}
    validations = {
        "synthetic": load_data("synthetic_validation"),
        "financial": load_data("financial_validation_60"),
    }
    control_choices = {}
    for phase in ("synthetic", "financial"):
        choices, rows = select_control_penalties(
            validations[phase], reference_np[phase]
        )
        control_choices[phase] = choices
        save(
            directory / f"{phase}_control_selection.json",
            {"selected": choices, "rows": rows, "uses_audit_labels": False},
        )
    # Fixed grids materialize before any new score; all candidates share them.
    grids = []
    for fi, family in enumerate(TRAIN_FAMILIES + UNSEEN_FAMILIES):
        for li, length in enumerate(cfg["synthetic_lengths"]):
            for world in cfg["synthetic_worlds"]:
                case = f"{family}_{length}_{world}"
                data = episodes(
                    151115000 + fi * 100 + li,
                    cfg["synthetic_evaluation_episodes_per_cell"],
                    length,
                    family,
                    world,
                )
                grids.append((case, family, length, world, data))
    controls = []
    for case, family, length, world, data in grids:
        for method in METHODS:
            p = control_predictions(
                data,
                reference_np["synthetic"],
                method,
                control_choices["synthetic"][method],
            )
            result, _ = metrics(p, data)
            controls.append(
                {
                    "case": case,
                    "family": family,
                    "length": length,
                    "world": world,
                    "method": method,
                    **result,
                }
            )
    save(directory / "synthetic_controls.json", controls)
    finance_controls = []
    for length in cfg["synthetic_lengths"]:
        data = load_data(f"financial_audit_{length}")
        for method in METHODS:
            p = control_predictions(
                data,
                reference_np["financial"],
                method,
                control_choices["financial"][method],
            )
            result, loss = metrics(p, data)
            np.savez_compressed(
                directory / f"financial_{length}_{method}.npz",
                prediction=p,
                episode_loss=loss,
                issue=data["issue"],
                asset=data["asset"],
            )
            dates = np.unique(data["issue"])
            result["equal_date_mse"] = float(
                np.mean([loss[data["issue"] == day].mean() for day in dates])
            )
            finance_controls.append({"length": length, "method": method, **result})
    save(directory / "financial_controls.json", finance_controls)
    neural, finance_neural, health = [], [], {}
    for parent in sorted((RUN / "coders").glob("b*_*")):
        assert read(parent / "complete.json")["status"] == "complete"
        health[parent.name] = {}
        for phase in ("synthetic", "financial"):
            model, checkpoint = load_model(parent, phase)
            ref = reference[phase]
            rows = [
                {
                    "penalty": float(p),
                    "validation": validate(model, validations[phase], ref, p)["mean"],
                }
                for p in cfg["regularization_grid"]
            ]
            penalty = min(rows, key=lambda r: r["validation"])["penalty"]
            save(
                directory / f"{parent.name}_{phase}_selection.json",
                {
                    "checkpoint_step": checkpoint["step"],
                    "regularization": penalty,
                    "rows": rows,
                    "uses_audit_labels": False,
                },
            )
            health[parent.name][phase] = codec_health(model, validations[phase])
            # Both checkpoints face the same synthetic reference and unseen laws.
            synth_ref = reference["synthetic"]
            for case, family, length, world, data in grids:
                result = neural_predictions(model, data, synth_ref, penalty)
                score, _ = metrics(result["prediction"], data, result)
                neural.append(
                    {
                        "parent": parent.name,
                        "phase": phase,
                        "case": case,
                        "family": family,
                        "length": length,
                        "world": world,
                        **score,
                    }
                )
            for length in cfg["synthetic_lengths"]:
                data = load_data(f"financial_audit_{length}")
                result = neural_predictions(
                    model, data, reference["financial"], penalty
                )
                score, loss = metrics(result["prediction"], data, result)
                dates = np.unique(data["issue"])
                score["equal_date_mse"] = float(
                    np.mean([loss[data["issue"] == day].mean() for day in dates])
                )
                finance_neural.append(
                    {"parent": parent.name, "phase": phase, "length": length, **score}
                )
                np.savez_compressed(
                    directory / f"financial_{parent.name}_{phase}_{length}.npz",
                    **result,
                    episode_loss=loss,
                    issue=data["issue"],
                    asset=data["asset"],
                )
            save(directory / "synthetic_neural.json", neural)
            save(directory / "financial_neural.json", finance_neural)
            save(directory / "codec_health.json", health)
            print(
                {
                    "scored": parent.name,
                    "phase": phase,
                    "penalty": penalty,
                    "seconds": time.monotonic() - started,
                },
                flush=True,
            )
    save(
        directory / "complete.json",
        {
            "status": "complete",
            "at_utc": utc(),
            "neural_coders": 4,
            "coder_checkpoints": 8,
            "synthetic_cases": len(grids),
            "unique_synthetic_episode_records": sum(len(g[-1]["f"]) for g in grids),
            "neural_optimizer_updates": 0,
            "historical_student_updates": 0,
            "seconds": time.monotonic() - started,
        },
    )
    print(read(directory / "complete.json"), flush=True)


if __name__ == "__main__":
    main()
