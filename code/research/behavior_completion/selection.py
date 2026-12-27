"""Predeclared completion selection: 2019 only, no best-seed harvesting."""

from __future__ import annotations

import numpy as np

from .common import CONFIG, RUN, read, save, utc


def select_representation():
    cfg = read(CONFIG)
    summaries = {}
    for cell in cfg["cells"]:
        scores = {}
        for seed in cfg["seeds"]:
            record = read(RUN / "parents" / f"{cell}_{seed}" / "complete.json")
            assert record["status"] == "complete"
            scores[str(seed)] = record["selection_loss"]
        values = np.array(list(scores.values()))
        summaries[cell] = {
            "mean_2019_loss": float(values.mean()),
            "std_across_five_seeds": float(values.std(ddof=1)),
            "seeds": scores,
        }
    winner = min(cfg["cells"], key=lambda cell: summaries[cell]["mean_2019_loss"])
    median = float(np.median(list(summaries[winner]["seeds"].values())))
    seed = min(
        cfg["seeds"],
        key=lambda s: (abs(summaries[winner]["seeds"][str(s)] - median), s),
    )
    result = {
        "chosen_cell": winner,
        "representative_seed": seed,
        "parent": f"{winner}_{seed}",
        "cells": summaries,
        "rule": "Lowest mean of five 2019 fit-issuer original-head selection losses; representative median-loss seed, not best seed",
        "later_or_calibration_outcomes_used": False,
        "at_utc": utc(),
    }
    save(RUN / "representation_selection.json", result)
    return result


if __name__ == "__main__":
    print(select_representation())
