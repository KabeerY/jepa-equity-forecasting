"""Post-result, zero-optimizer diagnostics. Writes only beside this script."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t

from response_function_v2.common import RUN, clean, sha
from response_function_v2.common_queries import independent_packet
from response_function_v2.evaluate import load_model, neural_predictions
from response_function_v2.model import blocked_support, tensor_batch
from response_function_v2.synthetic import episodes, law
from response_function_v2.train import load_data

OUT = Path(__file__).resolve().parent


def save(name, result):
    (OUT / name).write_text(json.dumps(clean(result), indent=2, sort_keys=True) + "\n")


@torch.no_grad()
def fit_with_metric(b, y, mask, g, penalty, prior=None):
    gram = torch.einsum("nlk,nld,nlj->ndkj", b, mask, b)
    rhs = torch.einsum("nlk,nld,nld->ndk", b, mask, y)
    if prior is not None:
        rhs = rhs + penalty * (g @ prior).T[None]
    system = gram + penalty * g[None, None]
    coefficients = torch.linalg.solve(system, rhs[..., None]).squeeze(-1)
    return coefficients.transpose(1, 2), system, rhs


@torch.no_grad()
def coordinate_case(model, data, reference, penalty):
    batch = tensor_batch(data)
    support = blocked_support(batch["f"].shape[1])
    b = model.basis(batch["f"][:, support])
    y = model.features(batch["y"][:, support])[..., :4]
    mask = model.feature_mask(batch["mask"][:, support])[..., :4].double()
    bq = model.basis(reference["queries"])
    br = model.basis(reference["f"])[None]
    yr = model.features(reference["y"])[None, ..., :4]
    mr = model.feature_mask(reference["mask"])[None, ..., :4].double()
    identity = torch.eye(model.basis_size, dtype=torch.float64)
    g = bq.T @ bq / len(bq) + 0.001 * identity
    prior, _, _ = fit_with_metric(br, yr, mr, g, 0.1)
    a, system, rhs = fit_with_metric(b, y, mask, g, penalty, prior[0])
    baseline = bq @ a
    official = model.estimate(batch, reference["queries"], reference, penalty, True)
    official_error = float((baseline - official["prediction"][..., :4]).abs().max())
    assert official_error < 1e-7, official_error
    # A genuinely separate solver checks one fitted system in each cell.
    independent = np.linalg.lstsq(system[0, 0].numpy(), rhs[0, 0].numpy(), rcond=None)[
        0
    ]
    independent_prediction = bq.numpy() @ independent
    solver_error = float(
        np.max(np.abs(independent_prediction - baseline[0, :, 0].numpy()))
    )
    assert solver_error < 1e-7, solver_error
    rows = []
    for scale in (0.5, 2.0):
        diagonal = torch.ones(model.basis_size, dtype=torch.float64)
        diagonal[4:] = scale
        transform = torch.diag(diagonal)
        tq, tr, tb = bq @ transform, br @ transform, b @ transform
        for mode in ("original_identity_jitter", "transformed_metric_control"):
            regularizer = (
                identity
                if mode == "original_identity_jitter"
                else transform.T @ transform
            )
            tg = tq.T @ tq / len(tq) + 0.001 * regularizer
            ta0, _, _ = fit_with_metric(tr, yr, mr, tg, 0.1)
            ta, _, _ = fit_with_metric(tb, y, mask, tg, penalty, ta0[0])
            predicted = tq @ ta
            delta = predicted - baseline
            rms = delta.square().mean((0, 1)).sqrt()
            signal_rms = baseline.square().mean((0, 1)).sqrt().clamp_min(1e-12)
            max_error = float(delta.abs().max())
            if mode == "transformed_metric_control":
                assert max_error < 1e-7, max_error
            rows.append(
                {
                    "scale": scale,
                    "mode": mode,
                    "rmse_by_coordinate": rms.numpy(),
                    "relative_rms_by_coordinate": (rms / signal_rms).numpy(),
                    "maximum_absolute_difference": max_error,
                }
            )
    return {
        "official_prediction_agreement": official_error,
        "independent_solver_agreement": solver_error,
        "transforms": rows,
    }


def exact_bias():
    rng = np.random.default_rng(151150703)
    b = rng.normal(size=(40, 4))
    q = rng.normal(size=(32, 4))
    g = q.T @ q / len(q) + 0.001 * np.eye(4)
    truth, prior = rng.normal(size=4), rng.normal(size=4)
    penalty = 10.0
    a = np.linalg.solve(b.T @ b + penalty * g, b.T @ b @ truth + penalty * g @ prior)
    bias = penalty * np.linalg.solve(b.T @ b + penalty * g, g @ (prior - truth))
    error = float(np.max(np.abs(a - truth - bias)))
    assert error < 1e-12
    # Exact, noiseless, scalar example; a fixed response slope of one never changes.
    return {
        "ridge_bias_identity_max_error": error,
        "noiseless_fixed_slope": 1.0,
        "prior_slope": 0.0,
        "penalty": 10.0,
        "driver_sums_of_squares": [40.0, 10.0],
        "estimated_slopes": [40.0 / 50.0, 10.0 / 20.0],
    }


def repetitions():
    reference = tensor_batch(load_data("synthetic_reference"))
    q = reference["queries"].numpy()
    rng = np.random.default_rng(151150702)
    records = []
    critical = float(student_t.ppf(0.9, 7))
    max_identity_error = 0.0
    # Shared synthetic reference and common observations make phase comparisons matched.
    for fi, family in enumerate(("interaction", "sinusoidal")):
        theta = rng.normal(0, 0.45, (8, 6))
        expanded = np.repeat(theta, 64, axis=0)
        truth = law(np.broadcast_to(q, (8, *q.shape)), theta, family)[0]
        for wi, world in enumerate(("base", "correlation_shift")):
            packet = independent_packet(
                151150710 + fi * 10 + wi, expanded, 60, family, world
            )
            for parent in sorted((RUN / "coders").glob("b16_*")):
                for phase in ("synthetic", "financial"):
                    model, state = load_model(parent, phase)
                    for penalty in (1.0, 10.0):
                        estimates = neural_predictions(
                            model, packet, reference, penalty, "reference"
                        )
                        p = estimates["prediction"][..., 0].reshape(8, 64, len(q))
                        v = estimates["mean_variance"][..., 0].reshape(p.shape)
                        supported = estimates["supported"][..., 0].reshape(p.shape)
                        squared_bias = (p.mean(1) - truth) ** 2
                        variance = p.var(1)
                        mse = ((p - truth[:, None]) ** 2).mean(1)
                        identity_error = float(
                            np.abs(mse - squared_bias - variance).max()
                        )
                        max_identity_error = max(max_identity_error, identity_error)
                        assert identity_error < 1e-10
                        covered = np.abs(p - truth[:, None]) <= critical * np.sqrt(v)
                        denominator = int(supported.sum())
                        records.append(
                            {
                                "parent": parent.name,
                                "phase": phase,
                                "selected_step": state["step"],
                                "penalty": penalty,
                                "family": family,
                                "world": world,
                                "functions": 8,
                                "replicates_per_function": 64,
                                "mean_mse": float(mse.mean()),
                                "squared_bias_plugin": float(squared_bias.mean()),
                                "squared_bias_mc_corrected": float(
                                    (squared_bias - p.var(1, ddof=1) / 64).mean()
                                ),
                                "sampling_variance": float(variance.mean()),
                                "reported_variance": float(v.mean()),
                                "coverage80_all": float(covered.mean()),
                                "coverage80_supported": float(
                                    (covered & supported).sum() / max(denominator, 1)
                                ),
                                "support_fraction": float(supported.mean()),
                                "per_function_mse": mse.mean(1),
                                "per_function_squared_bias": squared_bias.mean(1),
                                "per_function_sampling_variance": variance.mean(1),
                            }
                        )
            print({"repeated_sampling_complete": [family, world]}, flush=True)
    return {
        "records": records,
        "max_bias_variance_identity_error": max_identity_error,
        "scope": "Post-hoc signed-mean mechanism test; 8 functions per family, not financial confirmation.",
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    protocol_hash = sha(OUT / "PROTOCOL.md")
    old_manifest_hash = sha(RUN / "final_manifest.json")
    source_hashes = {
        str(p): sha(p) for p in sorted((RUN / "coders").glob("*/*_selected.pt"))
    }
    save(
        "review_contract.json",
        {
            "protocol_sha256": protocol_hash,
            "source_sha256": sha(__file__),
            "old_manifest_sha256": old_manifest_hash,
            "checkpoints": source_hashes,
            "neural_optimizer_updates": 0,
        },
    )
    refs = {
        p: tensor_batch(load_data(p + "_reference")) for p in ("synthetic", "financial")
    }
    data = {
        "synthetic": episodes(151150701, 32, 60, "interaction", "correlation_shift"),
        "financial": {
            k: v[:32]
            for k, v in load_data("financial_train_60").items()
            if k in ("f", "y", "mask")
        },
    }
    gauge = []
    for parent in sorted((RUN / "coders").glob("b*_*")):
        model, _ = load_model(parent, "financial")
        for domain in ("synthetic", "financial"):
            for penalty in (1.0, 10.0):
                result = coordinate_case(model, data[domain], refs[domain], penalty)
                gauge.append(
                    {
                        "parent": parent.name,
                        "domain": domain,
                        "penalty": penalty,
                        **result,
                    }
                )
    save("coordinate_diagnostic.json", {"cases": gauge, "exact_bias": exact_bias()})
    print({"coordinate_cases": len(gauge)}, flush=True)
    save("repeated_sampling.json", repetitions())
    assert sha(OUT / "PROTOCOL.md") == protocol_hash
    assert sha(RUN / "final_manifest.json") == old_manifest_hash
    assert all(sha(Path(p)) == value for p, value in source_hashes.items())
    save(
        "verification.json",
        {
            "status": "passed",
            "protocol_unchanged": True,
            "old_manifest_unchanged": True,
            "checkpoints_unchanged": len(source_hashes),
            "optimizer_updates": 0,
            "full_old_seal_verification": "separate command required",
            "outputs": {
                p.name: sha(p)
                for p in OUT.glob("*.json")
                if p.name != "verification.json"
            },
        },
    )
    print({"status": "complete", "optimizer_updates": 0}, flush=True)


if __name__ == "__main__":
    main()
