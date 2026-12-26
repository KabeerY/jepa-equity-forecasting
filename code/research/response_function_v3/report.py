"""Summarize already completed experiments; this module never fits or selects."""

from __future__ import annotations

import csv

import numpy as np

from .common import CONFIG, RUN, read, save, sha


def metrics(stage, row, cfg):
    tag = f"{row['name']}_p{row['penalty']}_" + ("debias" if row["debias"] else "ridge")
    data = read(RUN / stage / f"{tag}.json")
    primary = [r for r in data["scores"] if r["length"] == 60 and r["radius"] == 1]
    ordinary = [r for r in primary if r["world"] in cfg["null_worlds"][:4]]
    screen = [r for r in primary if r["world"] in cfg["null_worlds"]]
    monitoring = [
        r for r in data["monitor"] if r["radius"] == 1 and r["rule"] == "nuisance_max"
    ]
    nulls = [r for r in monitoring if r["world"] in cfg["null_worlds"]]
    changes = [r for r in monitoring if r["world"] == "mechanism_change"]
    return {
        "stage": stage,
        "name": row["name"],
        "penalty": row["penalty"],
        "debias": row["debias"],
        "practical": row["practical"],
        "common_query_mse_four": np.mean([r["mse"] for r in ordinary], axis=0).tolist(),
        "mean_signed_coverage": float(
            np.mean([r["coverage80_supported"][0] for r in ordinary])
        ),
        "mean_signed_width": float(
            np.mean([r["width_supported"][0] for r in ordinary])
        ),
        "minimum_signed_coverage": min(r["coverage80_supported"][0] for r in screen),
        "maximum_signed_width": max(r["width_supported"][0] for r in screen),
        "minimum_signed_support": min(r["support_fraction"][0] for r in screen),
        "worst_null_fraction": max(r["fraction"] for r in nulls),
        "minimum_large_change_power": min(r["fraction"] for r in changes),
        "financial_query_mse": data.get("financial_audit", {}).get("equal_date_mse"),
        **data["gate"],
    }


def main():
    assert not (RUN / "qualification_summary.json").exists()
    cfg = read(CONFIG)
    rows = []
    for stage in ("stage_a", "stage_b_evaluation"):
        rows.extend(
            metrics(stage, row, cfg) for row in read(RUN / stage / "summary.json")
        )
    with (RUN / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    variants = []
    for variant in ("FROZEN", "FINANCIAL", "REHEARSAL", "EXTRA_FINANCIAL"):
        fixed = [
            r
            for r in rows
            if r["stage"] == "stage_b_evaluation"
            and r["name"].startswith(variant + "_")
            and r["penalty"] == 1
            and not r["debias"]
        ]
        practical = [
            r
            for r in rows
            if r["stage"] == "stage_b_evaluation"
            and r["name"].startswith(variant + "_")
            and r["practical"]
        ]
        assert len(fixed) == len(practical) == 2
        vector = np.mean([r["common_query_mse_four"] for r in fixed], axis=0)
        variants.append(
            {
                "variant": variant,
                "paired_seeds": 2,
                "fixed_lambda1_common_query_mse_four": vector,
                "fixed_lambda1_average_four_mse": vector.mean(),
                "fixed_lambda1_worst_null": max(
                    r["worst_null_fraction"] for r in fixed
                ),
                "fixed_lambda1_minimum_power": min(
                    r["minimum_large_change_power"] for r in fixed
                ),
                "practical_financial_equal_date_mse": np.mean(
                    [r["financial_query_mse"] for r in practical]
                ),
                "any_practical_teacher_passes": any(
                    r["full_target_qualification"] for r in practical
                ),
            }
        )
    repeated = []
    for phase in ("synthetic", "financial"):
        for penalty in cfg["penalties"]:
            for mode in ("ridge", "debias"):
                values = []
                for seed in cfg["seeds"]:
                    values.extend(
                        read(
                            RUN / f"stage_a/b16_{seed}_{phase}_p{penalty}_{mode}.json"
                        )["repeated_sampling"]
                    )
                repeated.append(
                    {
                        "phase": phase,
                        "penalty": penalty,
                        "mode": mode,
                        **{
                            k: np.mean([r[k] for r in values], axis=0)
                            for k in (
                                "bias_squared_mc_corrected",
                                "sampling_variance",
                                "reported_variance",
                                "privileged_noiseless_estimation_mse",
                            )
                        },
                        "functions_per_family": 8,
                        "replicates_per_function": 64,
                        "scope": "two seeds, interaction/sinusoidal, base/correlation; evaluation-only oracle mean fits",
                    }
                )
    spans = []
    values = read(RUN / "span_diagnostic.json")["rows"]
    for variant in (
        "FROZEN",
        "FINANCIAL",
        "REHEARSAL",
        "EXTRA_FINANCIAL",
        "QUADRATIC",
        "KERNEL32",
    ):
        subset = [
            r
            for r in values
            if (r["name"].startswith(variant + "_") or r["name"] == variant)
            and r["penalty"] == 1
        ]
        mean = {
            k: np.mean([r[k] for r in subset], axis=0)
            for k in (
                "oracle_projection_floor",
                "oracle_mean_fit_mse",
                "design_and_shrinkage_excess_above_span",
            )
        }
        spans.append(
            {
                "variant": variant,
                **mean,
                "fraction_signed_noiseless_error_above_span": mean[
                    "design_and_shrinkage_excess_above_span"
                ][0]
                / mean["oracle_mean_fit_mse"][0],
                "scope": "finite reference-query projection, 8 functions/family; not a global representability guarantee",
            }
        )
    summary = {
        "scope": "inspected development teacher repair; completed support-to-query estimation, not an issued financial forecast",
        "qualification": "not_passed",
        "neural_teacher_qualification": "not_passed",
        "scientific_integrity_and_reliability_are_separate": True,
        "stage_a_models": 18,
        "stage_a_estimator_configurations": 84,
        "stage_b_parent_states": 8,
        "stage_b_adaptive_parents": 6,
        "stage_b_evaluation_models_including_controls": 12,
        "stage_b_estimator_configurations": 66,
        "stage_a_any_pilot_passes": any(
            r["full_target_qualification"] for r in rows if r["stage"] == "stage_a"
        ),
        "stage_b_pilot_passes": [
            r
            for r in rows
            if r["stage"] == "stage_b_evaluation" and r["full_target_qualification"]
        ],
        "statistical_control_status": "quadratic lambda10 one-step debias S1 passes StageB pilot only; fails StageA and is not validation-selected; no promotion",
        "historical_student_updates": 0,
        "teacher_optimizer_updates": 12000,
        "disposable_profile_updates": 240,
        "unit_optimizer_updates": 34,
        "main_student_campaign_started": False,
        "source_sha256": sha(__file__),
        "variants": variants,
        "repeated_sampling": repeated,
        "span_diagnostics": spans,
        "paired_sensitivities": read(RUN / "paired_sensitivities.json"),
        "ordinary_point_controls": [
            {
                k: r[k]
                for k in (
                    "method",
                    "selected_penalty",
                    "financial_equal_date_mse",
                    "synthetic_mean_function_mse",
                    "conditional_mean_inference_qualification",
                )
            }
            for r in read(RUN / "ordinary_point_controls.json")["results"]
        ],
        "single_recommendation": "Retain the corrected instrument; stop before historical student training. Submit the quadratic/bias-control operating-point replication to a separate design review before another learned-target campaign.",
        "cautions": [
            "S is an explicit function-class sensitivity assumption, not a learned truth or financial confidence guarantee.",
            "Test grid point-estimate screens are coarse; 64-function Wilson intervals are wide and not multiplicity adjusted.",
            "KERNEL32 is a fixed reference-RBF function-space arm; ordinary exact RBF ridge has point-only evidence and no conditional-mean coverage qualification here.",
            "Constructed same-function rehearsal adds supervision; no architectural/JEPA novelty claim follows.",
            "Single-comparison tests do not establish annual M6 monitoring or economic identity migration.",
        ],
    }
    save(RUN / "qualification_summary.json", summary)
    print(
        {
            "qualification": summary["qualification"],
            "configuration_rows": len(rows),
            "teacher_optimizer_updates": 12000,
        }
    )


if __name__ == "__main__":
    main()
