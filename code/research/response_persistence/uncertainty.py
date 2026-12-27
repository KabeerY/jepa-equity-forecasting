"""Correct omitted calendar segments in the preserved first readout, without rescoring."""

from __future__ import annotations

import json

import numpy as np

from worldline_models.company_response_v3_1.evaluation import paired_blocks

from .core import ARMS, date_average
from .run import PROJECT, RUN, gates, load_stage, save, sha


def interval(values, origins, *, length=60, draws=5000, seed=141114):
    result = paired_blocks(values, origins, block=length, count=draws, seed=seed)
    n = result["dates"]
    return {
        "mean": result["mean"],
        "interval95": result["interval"],
        "dates": n,
        "segments": result.get("segments", []),
        "effective_blocks": n / length,
        "complete_blocks": sum(k // length for k in result.get("segments", [])),
        "descriptive_only": result.get("descriptive_only", True),
        "all_calendar_segments_retained": True,
    }


def main():
    original = json.loads((RUN / "financial_results.json").read_text())
    stage = load_stage("score")
    group = np.asarray(original["fit_assets"])
    ds = date_average(stage["scores"], stage["valid"], group)
    receipt = original["selection"]
    a = ARMS.index(receipt["candidate"])
    fixed = {}
    for ref in dict.fromkeys(("OLD252", receipt["updated_control"])):
        c = ARMS.index(ref)
        blocks = []
        for b in range(2):
            record = {}
            for m, name in enumerate(("nll", "normalized_squared_error")):
                delta = ds[:, a, b, m] - ds[:, c, b, m]
                record[name] = {
                    str(length): interval(delta, stage["origins"], length=length)
                    for length in (30, 60, 120)
                }
                record[name]["relative_improvement"] = original["paired_comparisons"][
                    ref
                ][b][name]["relative_improvement"]
            blocks.append(record)
        fixed[ref] = blocks
    corrected = dict(original)
    corrected["paired_comparisons"] = fixed
    corrected["gates"] = gates(
        stage, original["results"]["score"]["fit_issuers"], fixed, receipt
    )
    corrected["analysis_revision"] = {
        "reason": "Preserve short calendar segments in paired resampling; see recorded correction.",
        "original_results_sha256": sha(RUN / "financial_results.json"),
        "correction_source_sha256": sha(__file__),
        "correction_protocol_sha256": sha(
            PROJECT
            / "docs/proposals/2026-11-14-response-persistence/UNCERTAINTY_CORRECTION.md"
        ),
        "estimates_selection_scores_targets_and_simulations_unchanged": True,
    }
    save("financial_results_uncertainty_v2.json", corrected)
    save(
        "analysis_status.json",
        {
            "authoritative_financial_readout": "financial_results_uncertainty_v2.json",
            "superseded_uncertainty_only": "financial_results.json",
            "new_neural_optimizer_updates": 0,
        },
    )
    print(
        json.dumps({"uncertainty_correction": "complete", "gates": corrected["gates"]})
    )


if __name__ == "__main__":
    main()
