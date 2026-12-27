"""Qualification decision from all planned fits, preserving failed screens."""

from __future__ import annotations

import numpy as np

from .common import CONFIG, DOCS, RUN, read, save, utc
from .synthetic import TRAIN_FAMILIES, UNSEEN_FAMILIES


def average(rows, key):
    return float(np.mean([r[key] for r in rows]))


def paired_financial_interval(parents, reference):
    arrays = []
    for parent in parents:
        with np.load(RUN / f"evaluation/financial_{parent}_financial_60.npz") as a:
            issue = a["issue"]
            arrays.append(a["episode_loss"])
    with np.load(RUN / f"evaluation/financial_60_{reference}.npz") as a:
        np.testing.assert_array_equal(a["issue"], issue)
        base = a["episode_loss"]
    dates = np.unique(issue)
    a = np.array([[v[issue == d].mean() for d in dates] for v in arrays])
    b = np.array([base[issue == d].mean() for d in dates])
    blocks = [np.flatnonzero(dates // 60 == block) for block in np.unique(dates // 60)]
    rng = np.random.default_rng(151120)
    gains = []
    for _ in range(5000):
        ids = np.concatenate(
            [blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]
        )
        seeds = rng.integers(len(parents), size=len(parents))
        gains.append(100 * (1 - a[seeds][:, ids].mean() / b[ids].mean()))
    return {
        "gain_percent": 100 * (1 - a.mean() / b.mean()),
        "seed_and_calendar_percentile95": np.quantile(gains, [0.025, 0.975]),
        "dates": len(dates),
        "calendar_blocks": len(blocks),
        "seeds": len(parents),
        "scope": "exploratory two-seed pilot, paired60-session blocks, not confirmation",
    }


def main():
    cfg = read(CONFIG)
    observed = read(RUN / "evaluation/synthetic_neural.json")
    controls = read(RUN / "evaluation/synthetic_controls.json")
    common = read(RUN / "common_queries/neural.json")
    common_controls = read(RUN / "common_queries/controls.json")
    financial = read(RUN / "evaluation/financial_neural.json")
    financial_controls = read(RUN / "evaluation/financial_controls.json")
    health = read(RUN / "evaluation/codec_health.json")
    nulls = read(RUN / "common_queries/stability.json")
    primary_worlds = (
        "base",
        "volatility_shift",
        "correlation_shift",
        "serial_dependence",
    )
    result = {
        "at_utc": utc(),
        "qualification": "not_passed",
        "main_financial_student_campaign_started": False,
        "candidate_coder_updates": 16000,
        "discarded_profile_updates": read(RUN / "preflight.json")[
            "disposable_profile_updates"
        ],
        "unit_optimizer_updates": 17,
        "capacity": {},
        "financial": {},
        "coders": {},
        "all_declared_cases_retained": True,
        "reason": "Mean-function estimation is useful, but uncertainty reliability and some representation-health screens fail; financially adapted functions give elevated environmental-shift alerts.",
    }
    for basis in cfg["basis_sizes"]:
        parents = [f"b{basis}_{seed}" for seed in cfg["seeds"]]
        result["capacity"][str(basis)] = {}
        for phase in ("synthetic", "financial"):
            rows = [
                r
                for r in common
                if r["parent"] in parents
                and r["phase"] == phase
                and r["length"] == 60
                and r["world"] in primary_worlds
            ]
            result["capacity"][str(basis)][phase] = {
                "common_function_mse": average(rows, "mean_mse"),
                "mean_coverage80_supported": average(rows, "mean_coverage80_supported"),
                "supported_fraction": average(rows, "supported_fraction"),
            }
        rows = [
            r
            for r in financial
            if r["parent"] in parents
            and r["phase"] == "financial"
            and r["length"] == 60
        ]
        result["financial"][str(basis)] = {
            "equal_date_query_mse": average(rows, "equal_date_mse"),
            "vs_pooled": paired_financial_interval(parents, "POOLED"),
            "vs_quadratic": paired_financial_interval(parents, "QUADRATIC"),
        }
        for parent in parents:
            checks = {}
            for phase in ("synthetic", "financial"):
                stats = health[parent][phase]
                rows = [
                    r
                    for r in common
                    if r["parent"] == parent
                    and r["phase"] == phase
                    and r["length"] == 60
                    and r["world"] in primary_worlds
                ]
                coverage = average(rows, "mean_coverage80_supported")
                checks[phase] = {
                    "learned_coordinate_std_min": min(stats["learned_coordinate_std"]),
                    "effective_rank": stats["effective_rank"],
                    "codec_return_activity_r2": [
                        stats["observable_codec_r2"][0],
                        stats["observable_codec_r2"][3],
                    ],
                    "learned_health_screen_pass": min(stats["learned_coordinate_std"])
                    > 0.02
                    and stats["effective_rank"] >= 2,
                    "mean_coverage80_supported": coverage,
                    "uncertainty_screen_pass": coverage >= 0.70,
                    "point_competence": {},
                }
                for name, families in [
                    ("familiar", TRAIN_FAMILIES),
                    ("unseen", UNSEEN_FAMILIES),
                ]:
                    a = [
                        r
                        for r in observed
                        if r["parent"] == parent
                        and r["phase"] == phase
                        and r["length"] == 60
                        and r["family"] in families
                    ]
                    b = [
                        r
                        for r in controls
                        if r["method"] == "POOLED"
                        and r["length"] == 60
                        and r["family"] in families
                    ]
                    gain = 100 * (
                        1
                        - average(a, "observed_query_mse")
                        / average(b, "observed_query_mse")
                    )
                    checks[phase]["point_competence"][name] = {
                        "gain_over_pooled_percent": gain,
                        "pass": gain >= 1,
                    }
                outside = [
                    r
                    for r in common
                    if r["parent"] == parent
                    and r["phase"] == phase
                    and r["length"] == 60
                    and r["world"] == "out_of_support"
                ]
                checks[phase]["remote_query_support_fraction"] = average(
                    outside, "supported_fraction"
                )
                checks[phase]["remote_support_screen_pass"] = (
                    checks[phase]["remote_query_support_fraction"] <= 0.05
                )
            result["coders"][parent] = checks
    result["common_function_controls"] = {
        m: average(
            [
                r
                for r in common_controls
                if r["length"] == 60
                and r["world"] in primary_worlds
                and r["method"] == m
            ],
            "mean_mse",
        )
        for m in ("POOLED", "QUADRATIC", "RANDOM16", "KERNEL", "TREE")
    }
    result["financial_controls"] = {
        r["method"]: r["equal_date_mse"]
        for r in financial_controls
        if r["length"] == 60
    }
    result["single_window_stability"] = {}
    for basis in cfg["basis_sizes"]:
        for phase in ("synthetic", "financial"):
            rows = [
                w
                for p, phases in nulls.items()
                if p.startswith(f"b{basis}_")
                for w in phases[phase]["worlds"]
            ]
            result["single_window_stability"][f"b{basis}_{phase}"] = {
                world: average(
                    [r for r in rows if r["world"] == world],
                    "alert_fraction_all_functions",
                )
                for world in (
                    "base",
                    "volatility_shift",
                    "correlation_shift",
                    "weak_excitation",
                    "mechanism_change",
                )
            }
    diagnosis = read(RUN / "frozen_diagnostics.json")["rows"]
    result["posthoc_diagnosis"] = []
    for variant in ("financial_basis", "synthetic_basis_swap"):
        for penalty in (0.1, 1.0, 10.0):
            rows = [
                r
                for r in diagnosis
                if r["variant"] == variant and r["penalty"] == penalty
            ]
            null = [
                w
                for r in rows
                for w in r["worlds"]
                if w["world"] == "correlation_shift"
            ]
            result["posthoc_diagnosis"].append(
                {
                    "variant": variant,
                    "penalty": penalty,
                    "function_mse": average(rows, "mean_function_mse"),
                    "mean_coverage80_supported": average(
                        rows, "mean_coverage80_supported"
                    ),
                    "correlation_shift_alert_fraction": average(
                        null, "alert_fraction_all_functions"
                    ),
                    "uses_inspected_audit": True,
                    "qualifies_no_model": True,
                }
            )
    result["previous_failed_version_updates"] = 16000
    result["total_qualification_coder_updates_across_versions"] = 32000
    result["numerical_precision"] = "float64; original failed float32 version retained"
    assert any(
        not item["financial"]["uncertainty_screen_pass"]
        for item in result["coders"].values()
    ), "Reassess report status if uncertainty now passes"
    save(RUN / "qualification_summary.json", result)
    DOCS.mkdir(parents=True, exist_ok=True)
    save(DOCS / "summary.json", result)
    c = result["capacity"]
    f = result["financial"]
    s = result["single_window_stability"]
    diag = {(r["variant"], r["penalty"]): r for r in result["posthoc_diagnosis"]}
    text = f"""# Response-function teacher qualification — corrected v2, November15,2026

**Status: useful point estimation, qualification not passed.** Four corrected shared teacher coders completed16000updates. The earlier float32 version also completed16000updates and failed its independent numerical audit; it is preserved. Total qualification work is32000candidate coder updates across both versions. The correction changes numerical precision, not architectures, data, objectives or budgets. No historical student,12-parent forecasting campaign, live model or identity detector was trained. The four coder jobs took{read(RUN / "campaign_status.json")["elapsed_seconds"]:.1f}coordinator seconds on two CPU workers. CPU profile median was{1000 * read(RUN / "preflight.json")["cpu"]["median_step_seconds"]:.2f}ms/update. MPS cannot run the required float64 precision and performed zero updates. Calibration/geometry, rather than GPU availability, is the next issue to resolve.

## What learned

At common market queries on the60-session, fully observed stable-function grid (base/scale/correlation/serial worlds, all six families), increasing the basis from8to16 reduces mean-function MSE from{c["8"]["synthetic"]["common_function_mse"]:.6f}to{c["16"]["synthetic"]["common_function_mse"]:.6f}, a{100 * (1 - c["16"]["synthetic"]["common_function_mse"] / c["8"]["synthetic"]["common_function_mse"]):.2f}%reduction over two paired seeds. The kernel control is{result["common_function_controls"]["KERNEL"]:.6f}; quadratic is{result["common_function_controls"]["QUADRATIC"]:.6f}. Larger function capacity helped here; the neural teacher is not the strongest conditional estimator. These are synthetic completed-period estimates, not issued forecasts or a JEPA advantage.

Real-data disjoint-query estimation uses2010-2014for coder fitting,2015-2016for selection,2017-2018for audit; all issuers belong to the legal fit population. No2019-or-later outcomes enter. At60sessions the16-basis mean equal-date MSE is{f["16"]["equal_date_query_mse"]:.6f}, versus pooled{result["financial_controls"]["POOLED"]:.6f}and quadratic{result["financial_controls"]["QUADRATIC"]:.6f}. Its gain is{f["16"]["vs_pooled"]["gain_percent"]:.2f}%over pooled and{f["16"]["vs_quadratic"]["gain_percent"]:.2f}%over quadratic. Two-seed/calendar intervals and all four coordinates are in the JSON; this pilot does not establish superiority over quadratic estimation. The teacher sees completed support observations and realized market drivers. These errors are not comparable to the older forecasting/risk percentages.

## Why it does not pass yet

Nominal80%mean-function intervals cover only{100 * c["16"]["synthetic"]["mean_coverage80_supported"]:.1f}%on supported common queries before financial adaptation, and{100 * c["16"]["financial"]["mean_coverage80_supported"]:.1f}%after it. The predeclared70%reliability screen fails. Support-weighting cannot compensate for confidence intervals that omit material bias or model error.

The larger adapted teacher flags{100 * s["b16_financial"]["correlation_shift"]:.1f}%of unchanged synthetic functions under a pure driver-correlation shift, compared with{100 * s["b16_synthetic"]["correlation_shift"]:.1f}%before financial adaptation. These are independently sampled single-window tests,64functions per family/seed, not annual M6 probabilities. Large planted changes are easy; that power does not repair nuisance false alarms. Weak-excitation cases abstain and are not counted as successful stable decisions.

Learned coordinates retain substantial variance and decode observed returns/activity well, but several checkpoints fail the effective-rank>=2screen. That proxy failure is retained; with two underlying outcome measurements it is not by itself proof that useful information collapsed. The separately failed uncertainty and shift tests already prevent promotion.

## Frozen diagnosis and next computation

Post-hoc exchanges across all four coders used no new optimizer steps. Holding the adapted coder fixed, reducing regularization10→1 lowers the averaged correlation-shift alert fraction from{100 * diag[("financial_basis", 10.0)]["correlation_shift_alert_fraction"]:.2f}%to{100 * diag[("financial_basis", 1.0)]["correlation_shift_alert_fraction"]:.2f}%. Swapping back only the earlier synthetic driver basis at the same regularization1 lowers it to{100 * diag[("synthetic_basis_swap", 1.0)]["correlation_shift_alert_fraction"]:.2f}%. Mean-interval coverage still remains inadequate. These inspected diagnostics identify both shrinkage and basis adaptation as contributors; neither exchange is selected or qualified from the audit.

The next justified experiment should preserve stable-function competence during financial adaptation and account for regularization/model bias in function uncertainty. Compare frozen versus adapted bases and identical statistical controls, with calibration chosen before fresh shift/function tests. Do not claim that simply naming a target a function made it invariant. A larger history encoder or longer forecast training would not directly repair the demonstrated target-certainty failure. Some validation curves still improve at their boundary, so this does not reject further optimization or the wider method family.

## Evidence and scope

The prepared manifest contains6936financial packet records across20/60/126sessions. The synthetic grid contains162cases and10368episode records, shared across arms; coupled worlds reuse functions and are not10368independent economic regimes. All cases and missingness variants remain. The response map has fixed return/risk/downside/activity anchors and four learned features; it is partially anchored. The larger basis is a prespecified capacity test, not a post-result extra architecture.

Financial outputs are in issue-known return-RMS and volume-reference units. Comparing periods for change detection must first restore common observable units; changing the issue normalization alone can otherwise change the represented function. This stage evaluates within-packet estimates and does not qualify a financial M6 comparison.

Source: qualified local cache, survivor-conditioned universe and modern-vintage/approximate-clock caveats retained. Prior-reference CIKs are excluded from scored episodes. Every history/label crosses neither a role boundary nor the2021reserve. All previous models, selectors, seals and negative results stay unchanged. No dashboard, slides/PDF, paid service, provider request or agent was used.

Eight construct checks include an adversarial ill-conditioned float64 solve, an actual optimizer update, exact model/EMA/optimizer/RNG resume, independent output masks, heldout-query poisoning, unsupported-query abstention, function geometry and all materialized episode clocks. This corrected version used120CPUprofile updates plus17unit-test updates; it has16000candidate coder updates. Across both versions those totals are240profile,34unit-test and32000candidate coder updates. Gradient/EMA paths and all checkpoint/data/source hashes are audited separately. See the study protocol for replay commands and the audit for checks actually rerun.
"""
    (DOCS / "README.md").write_text(text)
    print(
        {
            "qualification": result["qualification"],
            "report": str(DOCS / "README.md"),
            "main_student_updates": 0,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
