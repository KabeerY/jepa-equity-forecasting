"""Privileged reference projection separates span error from fitting error."""

from __future__ import annotations

import numpy as np

from response_function_v2.evaluate import load_model
from response_function_v2.train import load_data

from .common import BASE, CONFIG, RUN, read, save, setup, sha
from .draws import draw, parameters
from .estimator import Estimator
from .evaluate_b import load_parent


def main():
    setup()
    cfg = read(CONFIG)
    ref = load_data("synthetic_reference")
    entries = []
    for folder in sorted((RUN / "stage_b").glob("*_*")):
        if folder.is_dir() and (folder / "selected.pt").exists():
            model, _ = load_parent(folder)
            entries.append((folder.name, model, "NEURAL"))
    for parent in sorted((BASE / "coders").glob("b16_*")):
        for phase in ("synthetic", "financial"):
            model, _ = load_model(parent, phase)
            entries.append(("V2_" + parent.name + "_" + phase, model, "NEURAL"))
    entries.extend((k, None, k) for k in ("QUADRATIC", "KERNEL32"))
    rows = []
    for name, model, kind in entries:
        estimator = Estimator(ref, model, kind)
        psi = estimator.basis(estimator.queries) @ estimator.w
        for fi, family in enumerate(("interaction", "sinusoidal", "localized")):
            theta = parameters(cfg["repeated_sampling_seed"] + fi, 8)
            for wi, world in enumerate(("base", "correlation_shift")):
                data, oracle = draw(
                    cfg["repeated_sampling_seed"] + 100 + fi * 10 + wi,
                    theta,
                    60,
                    family,
                    world,
                    estimator.queries,
                )
                truth = oracle["query_mean"]
                best = np.einsum("qr,nqd->nrd", psi, truth) / len(psi)
                projection = psi @ best
                floor = ((projection - truth) ** 2).mean((0, 1))
                for penalty in (0.1, 1.0, 10.0):
                    predicted = estimator.estimate(
                        data, penalty, False, oracle_features=oracle["support_mean"]
                    )["prediction"]
                    mse = ((predicted - truth) ** 2).mean((0, 1))
                    excess = ((predicted - projection) ** 2).mean((0, 1))
                    np.testing.assert_allclose(
                        mse, floor + excess, atol=1e-8, rtol=1e-8
                    )
                    rows.append(
                        {
                            "name": name,
                            "family": family,
                            "world": world,
                            "penalty": penalty,
                            "oracle_projection_floor": floor,
                            "oracle_mean_fit_mse": mse,
                            "design_and_shrinkage_excess_above_span": excess,
                            "rank": estimator.rank["rank"],
                        }
                    )
    save(
        RUN / "span_diagnostic.json",
        {
            "scope": "privileged mathematical diagnosis only; never a feasible fit or selection input",
            "source_sha256": sha(__file__),
            "rows": rows,
            "optimizer_updates": 0,
        },
    )
    print({"span_diagnostic_rows": len(rows), "optimizer_updates": 0})


if __name__ == "__main__":
    main()
