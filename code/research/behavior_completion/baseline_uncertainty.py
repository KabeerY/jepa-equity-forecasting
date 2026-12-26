"""Declared-reference uncertainty, after fixed selection, without new fitting."""

from __future__ import annotations

import numpy as np

from information_expansion.analysis import paired_summary
from information_expansion.controls import read_samples

from .common import RUN, read, save, sha, utc
from .data import source_view
from .evaluate import paired_absolute
from .probability import score_rows


def main():
    view = source_view()
    data = read_samples("broad", "development")
    choice = read(RUN / "representation_selection.json")["parent"]
    output = {
        "selected_parent": choice,
        "new_fits": 0,
        "source_sha256": sha(__file__),
        "at_utc": utc(),
    }
    point = {}
    for name, path, key in [
        (choice, RUN / "parents" / choice / "development_outputs.npz", "observable"),
        ("RMS_EWMA", RUN / "baselines/development_predictions.npz", "RMS_EWMA"),
        ("HAR_PERSIST", RUN / "baselines/development_predictions.npz", "HAR_PERSIST"),
    ]:
        with np.load(path, allow_pickle=False) as z:
            point[name] = z[key]
    take = (view.split[data["asset"]] == "issuer_holdout") & view.canonical[
        data["asset"]
    ]
    probability = {}
    for reference in ("ZERO_EWMA", "FACTOR_EWMA"):
        result = {}
        with (
            np.load(
                RUN / "probability" / reference / "development_distributions.npz",
                allow_pickle=False,
            ) as a,
            np.load(
                RUN / "probability" / choice / "development_distributions.npz",
                allow_pickle=False,
            ) as b,
        ):
            df = read(RUN / "probability" / choice / "readout.json")["df"]
            for k, h in enumerate((1, 5, 20)):
                metrics_a = score_rows(
                    data["targets"][take, k],
                    a["location"][take, k],
                    a["calibrated_scale"][take, k],
                    df,
                )
                metrics_b = score_rows(
                    data["targets"][take, k],
                    b["location"][take, k],
                    b["calibrated_scale"][take, k],
                    df,
                )
                result[str(h)] = {
                    m: paired_absolute(
                        metrics_a[m], metrics_b[m], data["issue"][take], view.sessions
                    )
                    for m in ("nll", "crps", "direction_brier")
                }
        probability[reference] = result
    output["probability"] = probability
    output["strong_point_references"] = {}
    for reference in ("RMS_EWMA", "HAR_PERSIST"):
        output["strong_point_references"][reference] = {}
        for k, target in [(3, "log_risk20"), (4, "log_relative_volume20")]:
            loss_a = (point[reference][take, k] - data["targets"][take, k]) ** 2
            loss_b = (point[choice][take, k] - data["targets"][take, k]) ** 2
            output["strong_point_references"][reference][target] = paired_summary(
                loss_a, loss_b, data["issue"][take], view.sessions
            )
    save(RUN / "evaluation/baseline_uncertainty.json", output)
    print({"declared_reference_uncertainty": "complete", "new_fits": 0})


if __name__ == "__main__":
    main()
