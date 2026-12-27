"""Measure the saved H2-only display overlay separately from raw forecast scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from company_response_v3_1_delivery import restore_controls
from worldline_models.company_response_v3_1.campaign import load_model
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.evaluation import safe_mean
from worldline_models.company_response_v3_1.forecast import issue
from worldline_models.company_response_v3_1.training import save_json


def main():
    project = Path(__file__).resolve().parents[2]
    run = project / "artifacts/research/company_response_v3_1_2026-11-13_v1"
    torch.set_num_threads(1)
    data = CompanyData(project, run / "inputs_final")
    selected = json.loads((run / "inference_model.json").read_text())
    overlay = json.loads((run / "calibration.json").read_text())
    if selected["kind"] == "classical":
        model = restore_controls(data.stats, run / "classical_parameters.npz").model(
            selected["model_arm"]
        )
    else:
        model, _ = load_model(data, run / "fits" / selected["arm"] / "seed_61111")
    factors = np.asarray(overlay["factor80"])
    dates = data.stages["score"]
    measurements = []
    masks = []
    for t in dates:
        labels = data.labels([t], training=False)
        row = []
        for lead in (0, 1):
            f = issue(data, model, int(t), lead, count=256)
            lo, med, hi = np.quantile(f["terminal"], [0.1, 0.5, 0.9], axis=0)
            lower = med + factors * (lo - med)
            upper = med + factors * (hi - med)
            actual = labels["returns"][0]
            row.append(
                np.stack(
                    [
                        ((actual >= lo) & (actual <= hi)).astype(float),
                        ((actual >= lower) & (actual <= upper)).astype(float),
                        hi - lo,
                        upper - lower,
                    ],
                    -1,
                )
            )
        measurements.append(row)
        masks.append(labels["horizon_valid"][0])
    a = np.asarray(measurements)
    masks = np.asarray(masks)[:, None]
    years = np.array([int(data.sessions[int(t)][:4]) for t in dates])
    groups = {}
    for name, assets in (
        ("fit_issuers", data.fit_assets),
        ("heldout_issuers", ~data.fit_assets),
    ):
        groups[name] = {}
        for year in (None, *sorted(set(years))):
            valid = np.broadcast_to(
                masks & assets[None, None, :, None], a.shape[:-1]
            ).copy()
            if year is not None:
                valid &= (years == year)[:, None, None, None]
            per_date = safe_mean(a, valid[..., None], axis=(1, 2))
            scores = np.nanmean(per_date, 0)
            groups[name]["all" if year is None else str(year)] = {
                str(h): dict(
                    zip(
                        (
                            "raw_coverage80",
                            "display_coverage80",
                            "raw_width80",
                            "display_width80",
                        ),
                        scores[k].tolist(),
                        strict=True,
                    )
                )
                for k, h in enumerate((1, 5, 20))
            }
    # Replaying the raw selected forecasts must reproduce the primary coverage table.
    primary = json.loads((run / "results.json").read_text())["models"][selected["arm"]][
        "horizons"
    ]
    for h in ("1", "5", "20"):
        np.testing.assert_allclose(
            groups["fit_issuers"]["all"][h]["raw_coverage80"],
            primary[h]["cover80"],
            rtol=0,
            atol=1e-14,
        )
    save_json(
        run / "display_calibration_evaluation.json",
        {
            "selected": selected["arm"],
            "groups": groups,
            "factor80": factors.tolist(),
            "fit_period": overlay["fit_period"],
            "draws": 256,
            "raw_primary_coverage_reproduced": True,
            "raw_scores_changed": False,
            "scope": "H2-2016 fitted display-only overlay; score-period observations only evaluate it",
        },
    )
    print(json.dumps(groups["fit_issuers"]["all"]))


if __name__ == "__main__":
    main()
