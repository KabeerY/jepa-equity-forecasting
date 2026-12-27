"""Read-only summaries of issued flags and known-mechanism controls; no reselection."""

from __future__ import annotations

import json

import numpy as np

from .core import ARMS, date_average
from .run import RUN, load_stage, save
from .uncertainty import interval


def episode_count(flags, origins):
    count = 0
    last = -10000
    previous = False
    for k, origin in enumerate(origins):
        if k < 4 or origin - origins[k - 4] != 4:
            previous = False
            continue
        persistent = flags[k - 4 : k + 1].sum() >= 3
        if persistent and not previous and origin - last >= 60:
            count += 1
            last = int(origin)
        previous = persistent
    return count


def main():
    result = json.loads((RUN / "financial_results_uncertainty_v2.json").read_text())
    stage = load_stage("score")
    group = np.asarray(result["fit_assets"])
    receipt = result["selection"]
    a = ARMS.index(receipt["candidate"])
    flags = stage["issued_valid"] & (
        stage["statistic"] > receipt["issue_only_flag_threshold"]
    )
    valid = stage["valid"] & flags[..., None]
    ds = date_average(stage["scores"], valid, group)
    refs = {}
    for ref in dict.fromkeys(("OLD252", receipt["updated_control"])):
        c = ARMS.index(ref)
        blocks = []
        for b in range(2):
            v = ds[:, a, b, 1] - ds[:, c, b, 1]
            ci = interval(v, stage["origins"])
            ci["inferential_interval_available"] = ci["complete_blocks"] >= 3
            if not ci["inferential_interval_available"]:
                ci["unqualified_resample_range"] = ci["interval95"]
                ci["interval95"] = None
            blocks.append(
                {
                    "relative_mse_improvement": float(
                        1 - np.nanmean(ds[:, a, b, 1]) / np.nanmean(ds[:, c, b, 1])
                    ),
                    "paired_calendar_summary": ci,
                }
            )
        refs[ref] = blocks
    counts = np.array(
        [episode_count(flags[:, j], stage["origins"]) for j in range(len(group))]
    )
    exposure = stage["issued_valid"][:, group].sum() / 252
    directions = {}
    for subset, extra in (("all", np.ones_like(flags)), ("flagged", flags)):
        ok = (
            stage["valid"]
            & extra[..., None]
            & group[None, :, None]
            & (stage["gamma_energy"] >= 4)
        )
        blocks = []
        for b in range(2):
            w = np.where(ok[..., b], stage["gamma_energy"][..., b], 0)
            numer = np.where(ok[..., b], stage["gamma"][..., b] * w, 0).sum(1)
            den = w.sum(1)
            perdate = np.divide(
                numer, den, out=np.full_like(den, np.nan), where=den > 0
            )
            blocks.append(
                {
                    "reliable_issuer_blocks": int(ok[..., b].sum()),
                    "dates": int(np.isfinite(perdate).sum()),
                    "date_mean_directional_response": float(np.nanmean(perdate))
                    if np.isfinite(perdate).any()
                    else None,
                }
            )
        directions[subset] = blocks
    sims = json.loads((RUN / "simulation_results.json").read_text())
    known = {}
    for world in (
        "stable",
        "issuer_slope",
        "market_volatility",
        "issuer_residual_scale",
    ):
        raw = sims["worlds"][world]["known_onset_scores"]
        known[world] = {
            name: [float(1 - raw[name][b][1] / raw["OLD252"][b][1]) for b in range(2)]
            for name in (receipt["candidate"], receipt["updated_control"], "RECENT60")
        }
    save(
        "supplementary_diagnostics.json",
        {
            "selection_unchanged": True,
            "flagged_comparisons": refs,
            "descriptive_flag_episodes": {
                "fit_issuer_episodes": int(counts[group].sum()),
                "monitored_issuer_year_equivalents": float(exposure),
                "episodes_per_eligible_issuer_year": float(
                    counts[group].sum() / exposure
                ),
                "false_positive_interpretation": "unavailable without independent change labels",
            },
            "directional_measurement": directions,
            "directional_caveat": "Future excitation is outcome-only; shared old-anchor error can inflate apparent persistence.",
            "known_onset_simulated_mse_improvement_over_old": known,
            "known_onset_caveat": "Onset supplied only to choose this diagnostic issue, never to the monitored detector.",
        },
    )
    print(
        json.dumps(
            {
                "diagnostics_complete": True,
                "financial_flag_episodes": int(counts[group].sum()),
            }
        )
    )


if __name__ == "__main__":
    main()
