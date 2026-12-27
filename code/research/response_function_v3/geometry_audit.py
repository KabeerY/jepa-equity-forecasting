"""Full saved-estimator coordinate checks at both reference and heldout queries."""

from __future__ import annotations

import numpy as np

from response_function_v2.evaluate import load_model
from response_function_v2.train import load_data

from .common import BASE, CONFIG, RUN, read, save, setup, sha
from .estimator import Estimator


def main():
    setup()
    cfg = read(CONFIG)
    rng = np.random.default_rng(152151001)
    rows = []
    for parent in sorted((BASE / "coders").glob("b*_*")):
        for phase in ("synthetic", "financial"):
            model, _ = load_model(parent, phase)
            k = model.basis_size
            transforms = [
                ("half", np.diag([1] * 4 + [0.5] * (k - 4))),
                ("double", np.diag([1] * 4 + [2.0] * (k - 4))),
                ("permutation", np.eye(k)[:, rng.permutation(k)]),
                ("rotation", np.linalg.qr(rng.normal(size=(k, k)))[0]),
            ]
            for domain in ("synthetic", "financial"):
                ref = load_data(domain + "_reference")
                data = load_data(
                    "synthetic_validation"
                    if domain == "synthetic"
                    else "financial_train_60"
                )
                data = {
                    key: value[:16]
                    for key, value in data.items()
                    if key in ("f", "y", "mask")
                }
                queries = np.concatenate((ref["queries"], rng.normal(size=(32, 3))))
                original = Estimator(ref, model)
                for penalty in (1.0, 10.0):
                    for debias in (False, True):
                        base = original.estimate(data, penalty, debias, queries)
                        for name, transform in transforms:
                            changed = Estimator(
                                ref, model, transform=transform
                            ).estimate(data, penalty, debias, queries)
                            error = float(
                                abs(changed["prediction"] - base["prediction"]).max()
                            )
                            tolerance = 1e-7 * max(
                                1, float(abs(base["prediction"]).max())
                            )
                            assert error <= tolerance, (
                                parent.name,
                                phase,
                                domain,
                                name,
                                error,
                                tolerance,
                            )
                            np.testing.assert_allclose(
                                changed["variance"],
                                base["variance"],
                                atol=1e-6,
                                rtol=1e-7,
                            )
                            np.testing.assert_allclose(
                                changed["bias_unit"],
                                base["bias_unit"],
                                atol=1e-7,
                                rtol=1e-7,
                            )
                            rows.append(
                                {
                                    "parent": parent.name,
                                    "phase": phase,
                                    "domain": domain,
                                    "penalty": penalty,
                                    "debias": debias,
                                    "transform": name,
                                    "maximum_prediction_difference": error,
                                    "relative_scale_tolerance": tolerance,
                                }
                            )
                for tolerance in cfg["rank_sensitivity_tolerances"]:
                    alternate = Estimator(ref, model, tolerance=tolerance)
                    p = alternate.estimate(data)
                    rows.append(
                        {
                            "parent": parent.name,
                            "phase": phase,
                            "domain": domain,
                            "rank_tolerance": tolerance,
                            "rank": alternate.rank["rank"],
                            "full_rank": alternate.rank["full_rank"],
                            "maximum_prediction_difference": float(
                                abs(
                                    p["prediction"]
                                    - original.estimate(data)["prediction"]
                                ).max()
                            ),
                        }
                    )
    save(
        RUN / "geometry_verification.json",
        {
            "status": "passed",
            "source_sha256": sha(__file__),
            "cases": rows,
            "maximum_transformation_difference": max(
                r["maximum_prediction_difference"] for r in rows if "transform" in r
            ),
            "optimizer_updates": 0,
            "all_four_saved_coders_both_selected_phases": True,
        },
    )
    print(
        {
            "geometry_cases": len(rows),
            "max_difference": max(
                r["maximum_prediction_difference"] for r in rows if "transform" in r
            ),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
