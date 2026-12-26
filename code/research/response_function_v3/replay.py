"""Read-only saved-teacher replay with an independent augmented-SVD solve."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from response_function_v2.model import blocked_support
from response_function_v2.train import load_data

from .common import BASE, CONFIG, RUN, read, save, sha
from .draws import draw, parameters
from .estimator import Estimator
from .evaluate_b import load_parent
from .geometry import qr_fit


def svd_fit(design, target, mask, penalty, prior=None, debias=False):
    """Use SVD pseudoinverses, independently of the production QR routine."""
    n, length, rank = design.shape
    dims = target.shape[-1]
    prior = np.zeros((rank, dims)) if prior is None else prior
    coefficients = np.zeros((n, rank, dims))
    maps = np.zeros((n, dims, rank, length))
    shrinks = np.zeros((n, dims, rank, rank))
    for row in range(n):
        for d in range(dims):
            root = np.sqrt(mask[row, :, d])
            augmented = np.vstack(
                (design[row] * root[:, None], np.sqrt(penalty) * np.eye(rank))
            )
            u, singular, vh = np.linalg.svd(augmented, full_matrices=False)
            inverse = (vh.T / singular) @ u.T
            values = np.r_[target[row, :, d] * root, np.sqrt(penalty) * prior[:, d]]
            coef = inverse @ values
            mapping = inverse[:, :length] * root
            shrink = inverse[:, length:] * np.sqrt(penalty)
            if debias:
                coef = coef + shrink @ (coef - prior[:, d])
                mapping = (np.eye(rank) + shrink) @ mapping
                shrink = shrink @ shrink
            coefficients[row, :, d] = coef
            maps[row, d] = mapping
            shrinks[row, d] = shrink
    return coefficients, maps, shrinks


def compute():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    receipt = {
        "scope": "selected frozen weights; completed support observations; no issued forecast",
        "optimizer_updates": 0,
        "source_sha256": sha(__file__),
        "configuration_sha256": sha(CONFIG),
        "cases": [],
    }
    maximum = 0.0
    for folder in sorted((RUN / "stage_b").glob("*_*")):
        if not folder.is_dir() or not (folder / "selected.pt").exists():
            continue
        model, state = load_parent(folder)
        selection = read(RUN / f"stage_b_evaluation/{folder.name}_selection.json")[
            "choice"
        ]
        options = [(selection["penalty"], selection["debias"]), (1.0, True)]
        for domain in ("financial", "synthetic"):
            reference = load_data(domain + "_reference")
            estimator = Estimator(reference, model)
            if domain == "financial":
                data = {k: v[:3] for k, v in load_data("financial_audit_60").items()}
            else:
                data, _ = draw(
                    160151002,
                    parameters(160151001, 3),
                    60,
                    "sinusoidal",
                    "correlation_shift",
                    estimator.queries,
                )
            support = blocked_support(60).numpy()
            psi = estimator.basis(data["f"][:, support]) @ estimator.w
            target = estimator.features(data["y"][:, support])
            from response_function_v2.controls import obs_mask

            mask = obs_mask(data["mask"][:, support])
            prior = svd_fit(
                estimator.psi_reference[None],
                estimator.phi_reference[None],
                estimator.mask_reference[None],
                0.1,
            )[0][0]
            np.testing.assert_allclose(prior, estimator.prior, atol=1e-9, rtol=1e-9)
            for penalty, debias in options:
                expected = svd_fit(psi, target, mask, penalty, prior, debias)
                actual = qr_fit(psi, target, mask, penalty, estimator.prior, debias)
                for a, b in zip(expected, actual):
                    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9)
                    maximum = max(maximum, float(np.abs(a - b).max()))
                result = estimator.estimate(data, penalty, debias)
                prediction = (
                    estimator.basis(estimator.queries) @ estimator.w
                ) @ expected[0]
                np.testing.assert_allclose(
                    prediction, result["prediction"], atol=1e-9, rtol=1e-9
                )
                receipt["cases"].append(
                    {
                        "parent": folder.name,
                        "domain": domain,
                        "step": state["step"],
                        "penalty": penalty,
                        "debias": debias,
                        "checkpoint_sha256": sha(folder / "selected.pt"),
                        "reference_sha256": sha(BASE / f"data/{domain}_reference.npz"),
                        **{
                            k: result[k]
                            for k in (
                                "prediction",
                                "variance",
                                "bias_unit",
                                "supported",
                                "outcome_noise",
                            )
                        },
                    }
                )
    receipt["independent_svd_maximum_difference"] = maximum
    receipt["independent_svd_checks_prior_coefficients_observation_maps_bias_maps"] = (
        True
    )
    return receipt


def verify():
    saved = read(RUN / "replay_receipt.json")
    current = compute()
    assert len(saved["cases"]) == len(current["cases"]) == 32
    assert saved["source_sha256"] == current["source_sha256"]
    assert saved["configuration_sha256"] == current["configuration_sha256"]
    values = 0
    for expected, actual in zip(saved["cases"], current["cases"]):
        for key in (
            "parent",
            "domain",
            "step",
            "penalty",
            "debias",
            "checkpoint_sha256",
            "reference_sha256",
        ):
            assert expected[key] == actual[key], key
        for key in ("prediction", "variance", "bias_unit", "outcome_noise"):
            np.testing.assert_allclose(
                actual[key], expected[key], atol=1e-10, rtol=1e-10
            )
            values += np.asarray(actual[key]).size
        np.testing.assert_array_equal(actual["supported"], expected["supported"])
    return {
        "status": "passed",
        "replayed_cases": len(current["cases"]),
        "replayed_numeric_values": values,
        "independent_svd_maximum_difference": current[
            "independent_svd_maximum_difference"
        ],
        "optimizer_updates": 0,
        "writes_to_run": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.record:
        assert not (RUN / "replay_receipt.json").exists()
        save(RUN / "replay_receipt.json", compute())
    print(json.dumps(verify(), sort_keys=True))
