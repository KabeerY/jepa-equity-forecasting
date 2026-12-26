"""Post-hoc frozen component checks; never retune or promote from audit results."""

from __future__ import annotations

import copy

import numpy as np

from .common import RUN, save, setup, sha, utc
from .common_queries import score, stability
from .evaluate import load_model, neural_predictions
from .model import tensor_batch
from .synthetic import TRAIN_FAMILIES, UNSEEN_FAMILIES, episodes
from .train import load_data


def main():
    setup()
    reference = tensor_batch(load_data("synthetic_reference"))
    q = reference["queries"].numpy()
    rows = []
    for parent in sorted((RUN / "coders").glob("b*_*")):
        financial, _ = load_model(parent, "financial")
        initial, _ = load_model(parent, "synthetic")
        for variant in ("financial_basis", "synthetic_basis_swap"):
            model = copy.deepcopy(financial)
            if variant == "synthetic_basis_swap":
                model.driver.load_state_dict(initial.driver.state_dict())
            for penalty in (0.1, 1.0, 10.0):
                values = []
                for fi, family in enumerate(TRAIN_FAMILIES + UNSEEN_FAMILIES):
                    for world in (
                        "base",
                        "volatility_shift",
                        "correlation_shift",
                        "serial_dependence",
                    ):
                        data = episodes(
                            151115000 + fi * 100 + 1, 64, 60, family, world, queries=q
                        )
                        result = neural_predictions(
                            model, data, reference, penalty, "reference"
                        )
                        s = score(result["prediction"], data["truth"], result, 60)
                        values.append(
                            {k: v for k, v in s.items() if k != "per_function_mse"}
                        )
                null = stability(model, reference, penalty, 15111900)
                rows.append(
                    {
                        "parent": parent.name,
                        "variant": variant,
                        "penalty": penalty,
                        "mean_function_mse": float(
                            np.mean([x["mean_mse"] for x in values])
                        ),
                        "mean_coverage80_supported": float(
                            np.mean([x["mean_coverage80_supported"] for x in values])
                        ),
                        "worlds": null["worlds"],
                    }
                )
                print(
                    {"diagnosed": parent.name, "variant": variant, "penalty": penalty},
                    flush=True,
                )
        save(
            RUN / "frozen_diagnostics.json",
            {
                "scope": "Post-hoc after inspected qualification; no new selection or repaired qualification claim",
                "source_sha256": sha(__file__),
                "neural_optimizer_updates": 0,
                "at_utc": utc(),
                "rows": rows,
            },
        )


if __name__ == "__main__":
    main()
