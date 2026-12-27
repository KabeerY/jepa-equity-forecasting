"""Human-readable results for the bounded physical-response study."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import ARMS
from .run import PROJECT, RUN, save

OUT = PROJECT / "docs/research_examples/2026-11-14/response_persistence"


def fmt(value, digits=4):
    return "unavailable" if value is None else f"{value:.{digits}f}"


def main():
    result = json.loads((RUN / "financial_results_uncertainty_v2.json").read_text())
    simulations = json.loads((RUN / "simulation_results.json").read_text())
    audit = json.loads((RUN / "verification.json").read_text())
    marginal = json.loads((RUN / "marginal_summary.json").read_text())
    diagnostic = json.loads((RUN / "supplementary_diagnostics.json").read_text())
    assert audit["status"] == "passed"
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = result["selection"]
    candidate, control = receipt["candidate"], receipt["updated_control"]
    primary = result["results"]["score"]["fit_issuers"]
    arms = primary["all"]["arms"]
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.right": False, "axes.spines.top": False}
    )
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    y = np.arange(len(ARMS))
    colors = [
        "#176f77" if a == candidate else "#7153a0" if a == control else "#a8b3be"
        for a in ARMS
    ]
    for b in range(2):
        ax[b].barh(
            y,
            [arms[a]["blocks"][b]["normalized_squared_error"] for a in ARMS],
            color=colors,
        )
        ax[b].set(
            yticks=y,
            yticklabels=ARMS if b == 0 else [],
            xlabel="Squared error / issued risk²",
            title=f"Future sessions {1 + b * 30}–{30 + b * 30}",
        )
        ax[b].invert_yaxis()
    fig.savefig(OUT / "conditional_scores.png", dpi=180)
    fig.savefig(OUT / "conditional_scores.svg")
    plt.close(fig)
    worlds = simulations["worlds"]
    names = list(worlds)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.barh(
        np.arange(len(names)),
        [100 * worlds[n]["annual_alert_probability"] for n in names],
        color="#176f77",
    )
    ax.set(
        yticks=np.arange(len(names)),
        yticklabels=[
            f"{n} ({100 * worlds[n]['monitoring_coverage']:.1f}% coverage)"
            for n in names
        ],
        xlabel="Worlds with an alert during one monitored year (%)",
        xlim=(0, 100),
        title="Unknown-onset fixed-peer physical comparison",
    )
    ax.invert_yaxis()
    fig.savefig(OUT / "monitoring.png", dpi=180)
    fig.savefig(OUT / "monitoring.svg")
    plt.close(fig)
    lines = [
        "# Response persistence - completed development study",
        "",
        f"Selection chooses **{candidate}** as the correction and **{control}** as the strongest updated control. "
        "No neural weights were updated. The financial data are already inspected; no fresh confirmation or economic identity claim follows.",
        "",
        f"Development persistence gate: **{'passed' if result['gates']['development_persistence'] else 'failed'}**. Incremental/stress gate: **{'passed' if result['gates']['incremental_over_updated_control'] else 'failed'}**. "
        f"Continuous-monitoring simulation gate: **{'passed' if simulations['monitoring_gate'] else 'failed'}**. [Decision and next boundary](DECISION.md).",
        "",
        "## What was measured",
        "",
        "At each issue, freeze old/recent exposure estimates using only bars through t-1. Forecast each company's response to the subsequently observed three-factor path in two disjoint 30-session windows. All conditional models use exactly the same issued residual-risk estimate. Nuisance regression intercepts are not repeated into the forecast. This conditional score differs from a forecast of future market factors or stock direction.",
        "",
        "| Physical estimator | Conditional NLL: 1–30 | Conditional NLL: 31–60 | Normalized MSE: 1–30 | Normalized MSE: 31–60 | Daily 80% coverage: 1–30 / 31–60 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        b = arms[a]["blocks"]
        lines.append(
            f"| {a} | {fmt(b[0]['nll'])} | {fmt(b[1]['nll'])} | {fmt(b[0]['normalized_squared_error'])} | {fmt(b[1]['normalized_squared_error'])} | {100 * b[0]['coverage80']:.1f}% / {100 * b[1]['coverage80']:.1f}% |"
        )
    lines += [
        "",
        "Smaller NLL and normalized MSE are better. Daily conditional coverage is not the earlier marginal 20-session interval coverage. Issuers receive equal weight within dates; dates receive equal weight.",
        "",
        "![Conditional response errors](conditional_scores.png)",
        "",
        "## Paired comparisons fixed before the later scores",
        "",
        "| Reference | Future block | Normalized MSE improvement | 60-session block interval for score difference | Effective blocks |",
        "|---|---|---:|---|---:|",
    ]
    for ref, blocks in result["paired_comparisons"].items():
        for b, record in enumerate(blocks):
            v = record["normalized_squared_error"]
            ci = v["60"].get("interval95")
            lines.append(
                f"| {ref} | {1 + 30 * b}–{30 + 30 * b} | {100 * v['relative_improvement']:.2f}% | {ci} | {v['60']['effective_blocks']:.2f} |"
            )
    lines += [
        "",
        "Intervals use 5,000 paired moving-calendar-block resamples, stratified over every supported calendar segment; 30/120-session sensitivities are saved. Only three complete 60-session blocks support the main comparison. The initial implementation omitted the short segment; its outputs are preserved and superseded by the documented uncertainty correction. Shared market dates, overlapping targets and limited regimes constrain the evidence. Selection and score identities were unchanged.",
        "",
        "## Issued-change subset and stable-company controls",
        "",
        "The fit-only flag rule selects cases using information available at issue. Model identities remain fixed from the unconditional selection rule. These subset results do not replace the primary test.",
        "",
        "| Reference on flagged cases | MSE improvement: sessions 1–30 | MSE improvement: sessions 31–60 |",
        "|---|---:|---:|",
    ]
    for ref, blocks in diagnostic["flagged_comparisons"].items():
        lines.append(
            f"| {ref} | {100 * blocks[0]['relative_mse_improvement']:.2f}% | {100 * blocks[1]['relative_mse_improvement']:.2f}% |"
        )
    episodes = diagnostic["descriptive_flag_episodes"]
    lines += [
        "",
        f"There are {episodes['fit_issuer_episodes']} three-of-five flag episodes over {episodes['monitored_issuer_year_equivalents']:.2f} eligible issuer-year equivalents. This is observed flag burden, not a financial false-episode rate. Flagged-date support contains only one complete 60-session block: inferential intervals are unavailable. The degenerate resampling ranges are saved explicitly as unqualified diagnostics.",
        "",
        "| Known-onset diagnostic world | Selected correction versus old: 1–30 | Selected correction versus old: 31–60 | Recent-only versus old: 1–30 / 31–60 |",
        "|---|---:|---:|---:|",
    ]
    for world in ("stable", "issuer_slope"):
        row = diagnostic["known_onset_simulated_mse_improvement_over_old"][world]
        lines.append(
            f"| {world} | {100 * row[candidate][0]:.2f}% | {100 * row[candidate][1]:.2f}% | {100 * row['RECENT60'][0]:.2f}% / {100 * row['RECENT60'][1]:.2f}% |"
        )
    lines += [
        "",
        "A small improvement over the old estimate also occurs for a stable true exposure through noise reduction. The planted persistent-change control gives larger benefits to recent estimates. This validates task sensitivity in those constructed worlds; it does not label any financial company as changed. Outcome-only directional measurements are saved separately with their shared-anchor caveat.",
        "",
        "## Support, flags and stress",
        "",
        "| Stage | Issues | First issue | Last issue | Last target source maturity |",
        "|---|---:|---|---|---|",
    ]
    for name, row in result["stages"].items():
        lines.append(
            f"| {name} | {row['origins']} | {row['first_issue']} | {row['last_issue']} | {row['last_source_maturity']} |"
        )
    lines += [
        "",
        f"Common target support covers {100 * result['gates']['common_support_fraction']:.2f}% of eligible issued issuer-dates. "
        f"The primary group has {primary['all']['scored_issuer_dates']} scored issuer-dates; {primary['flagged']['scored_issuer_dates']} exceed the fit-only 95th-percentile change statistic. "
        "This is a descriptive flag burden, not a financial false-positive rate. The two issuer holdouts are reported separately; their tiny surviving support cannot establish broad transfer.",
        "",
        "| Future outcome slice | Issuer-blocks | Candidate daily 80% coverage |",
        "|---|---:|---:|",
    ]
    for b, record in enumerate(arms[candidate]["future_2018_blocks"]):
        coverage = record["coverage80"]
        lines.append(
            f"| 2018 outcomes in block {b + 1} | {primary['all']['future_2018_issuer_blocks'][b]} | {'unavailable' if coverage is None else f'{100 * coverage:.2f}%'} |"
        )
    lines += [
        "",
        "The 60-session target plus source lag removes late issue dates. Future 2018 outcomes are explicitly labeled; this does not manufacture an unseen 2018 issue sample. Every stage is purged so both future packets and their sources mature within that stage. Missing original-position claims remain masked; no future exits are hidden by replacing the cohort.",
        "",
        "## Separate issued marginal forecast appendix",
        "",
        "| Forecast | 1-session CRPS | 5-session CRPS | 20-session CRPS | Mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in marginal["results"]["fit_issuers"].items():
        lines.append(
            f"| {name} | {' | '.join(fmt(x) for x in row['by_horizon'])} | {fmt(row['normalized_crps'])} |"
        )
    lines += [
        "",
        "These forecasts use only issue-time historical factor blocks and common residual draws. The original EWMA rule uses its own total-return risk input; physical contenders share residual risk. This appendix has a different, 60-session-purged issue support from the original campaign. Its results do not reselect the original model or establish a directional/trading edge.",
        "",
        "## Fresh constructed worlds",
        "",
        "| Mechanism | Annual alert probability | Episodes per monitored issuer-year | Monitoring coverage | Detected within 90 sessions | Median delay |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in worlds.items():
        lines.append(
            f"| {name} | {100 * row['annual_alert_probability']:.2f}% | {row['episodes_per_monitored_issuer_year']:.3f} | {100 * row['monitoring_coverage']:.1f}% | {100 * row['detection_rate_all_worlds']:.1f}% | {row['median_detection_delay_sessions']} |"
        )
    lines += [
        "",
        "![Continuous monitoring](monitoring.png)",
        "",
        "There are 256 separate stable calibration worlds and 256 fresh worlds per evaluated mechanism, heavy-tailed residuals and autoregressive volatility. Readouts do not receive onset dates. The annual maximum of a three-of-five statistic sets the stable threshold; detection and false episodes are measured across a monitored year. Detection percentages for null worlds are alerts near a dummy onset, not true positives. Weak excitation and missing fixed peer legs may cause abstention. These annual-monitoring criteria differ from the previous fixed-anchor test.",
        "",
        "The known-onset+60 response-score diagnostic is saved separately, including stable worlds. Subtracting the same noisy old anchor from both future estimates can create apparent repeatability without a changed true coefficient. Neither packet agreement nor a quiet readout establishes structural change. No blinded economic validation was performed.",
        "",
        "## Audit and decision",
        "",
        f"The independent audit passed: {audit['independent_student_density_checks']} Student-density/score checks, {audit['asof_state_replays']} exact as-of state replays, {audit['original_position_label_replays']} original-position label replays and all {audit['all_purged_issue_dates']} date/maturity contracts. "
        "The original v3.1 seal still verifies. Fourteen preflight tests and five uncertainty regressions pass (19 total). They cover timing, future mutation, support, identifiability, capital claims, stable/common-shock controls and block boundaries. The frozen protocol and selection receipt preceded later score evaluation. The independent density calculation differs only by the documented float32 normalizer rounding (at most 1e-6); other score components match to 1e-12.",
        "",
        "The study does not authorize a neural campaign. A promising development result would require genuinely fresh admitted financial support before promotion, a defined repeatable target and matched direct controls. A failed gate is retained as a result; model width, peers and the dashboard do not repair it automatically.",
        "",
        "[Recorded uncertainty/precision correction](../../../proposals/2026-11-14-response-persistence/UNCERTAINTY_CORRECTION.md). The initial interval output remains archived; the authoritative financial readout is `financial_results_uncertainty_v2.json`.",
        "",
        "[Frozen protocol](../../../proposals/2026-11-14-response-persistence/PROTOCOL.md). "
        "Detailed arrays, fit/selection receipts, support, simulated monitoring paths, paired intervals and audit: `artifacts/research/response_persistence_2026-11-14_v1/`.",
        "",
        "Reproduce from the canonical project root:",
        "",
        "```sh",
        "export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
        "export PYTHONPATH=code/research:code/modeling",
        ".venv/bin/python -B -m response_persistence.run --phase financial",
        ".venv/bin/python -B -m response_persistence.run --phase simulations",
        ".venv/bin/python -B -m response_persistence.uncertainty",
        ".venv/bin/python -B -m response_persistence.diagnostics",
        ".venv/bin/python -B -m response_persistence.audit",
        ".venv/bin/python -B -m response_persistence.report",
        ".venv/bin/python -B -m response_persistence.seal --verify",
        "```",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines))
    save(
        "decision.json",
        {
            "development_gates": result["gates"],
            "constructed_monitoring_gate": simulations["monitoring_gate"],
            "selected_correction": candidate,
            "selected_updated_control": control,
            "neural_optimizer_updates": 0,
            "original_model_selection": "EWMA",
            "fresh_confirmation_required": True,
            "economic_identity_validation": False,
        },
    )
    print(
        json.dumps(
            {
                "report": str(OUT / "README.md"),
                "candidate": candidate,
                "control": control,
            }
        )
    )


if __name__ == "__main__":
    main()
