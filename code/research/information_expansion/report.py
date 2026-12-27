"""Render the measured preparation readout from saved artifacts."""

from __future__ import annotations

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import PROJECT, load, save

REPORT = PROJECT / "docs/research_examples/2026-11-14/information_expansion"


def percent(value):
    return f"{100 * value:.2f}%"


def gain(value):
    a, b = value["paired_calendar_block_descriptive_95"]
    return f"{percent(value['relative_loss_reduction_b_over_a'])} [{percent(a)}, {percent(b)}]"


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    verification = load("verification.json")
    paired = load("broad/paired_controls.json")["development"]["issuer_holdout"]
    metadata = load("broad/manifest.json")
    support = load("broad/era_and_availability_ledger.json")
    profile = load("compute_profile.json")
    physical = load("environment_falsifiers.json")["results"]
    population = {
        "current_securities": len(metadata["tickers"]),
        "current_issuers": len(set(metadata["ciks"])),
        "assigned_security_splits": dict(Counter(metadata["issuer_split"])),
        "assigned_fit_issuers": len(
            set(
                c
                for c, s in zip(metadata["ciks"], metadata["issuer_split"], strict=True)
                if s == "fit"
            )
        ),
        "eligible_canonical_fit_issuers": support["fit"]["fit"]["eligible_issuers"],
        "eligible_canonical_fit_rows": support["fit"]["fit"][
            "eligible_canonical_security_rows"
        ],
        "protected_original_security_count": metadata["issuer_split"].count(
            "protected_original_cohort"
        ),
        "number_of_source_sessions": len(metadata["sessions"]),
        "historical_index_population_qualified": False,
        "later_original_cohort_population_qualified": False,
        "effective_calendar_support": load("broad/support_ledger.json")["folds"],
        "old_benchmark_preserved": True,
    }
    save("population_summary.json", population)
    rights = {
        "checked_date": "2026-11-14",
        "new_paid_services": False,
        "outreach": False,
        "cloud_uploads": 0,
        "source_rights_are_not_implied_by_http_200": True,
        "sources": [
            {
                "source": "existing current-stock/market raw parquet cache",
                "status": "approximate retrospective development",
                "quality": "survivor-conditioned; vendor split-comparable capital proxy, not a historical claim master",
                "ml_redistribution_cloud_entitlements": "not established by this preparation",
                "network_downloads_added": 0,
            },
            {
                "source": "qualified WIKI original 32-security benchmark",
                "status": "existing local research source with frozen action/exit conventions",
                "quality": "old label domain retained; newly rebuilt input features and new control fits are a separate study",
                "redistribution_cloud_entitlements": "not expanded",
            },
            {
                "source": "SEC CompanyFacts local raw cache",
                "status": "admitted accession/period/concept-consistent USD ratios with provenance",
                "url": "https://www.sec.gov/search-filings/edgar-application-programming-interfaces",
                "limitation": "modern vintage, no original accepted timestamps or complete revision archive; filed plus one exchange session fallback",
                "new_sec_requests": 0,
            },
            {
                "source": "Cboe VIX/VIX3M historical CSV",
                "status": "public price crosscheck; only independently matching cached dates admitted",
                "url": "https://www.cboe.com/tradable-products/vix/vix-historical-data",
                "ml_redistribution_cloud_entitlements": "not granted or inferred by this download",
            },
            {
                "source": "Alpaca historical bars",
                "status": "authenticated free-account coverage/units probe only; all rows quarantined from model views",
                "url": "https://docs.alpaca.markets/us/docs/about-market-data-api",
                "requests": "eight bounded data GETs plus one authentication sanity GET, zero account/subscription/trading mutations",
                "limitation": "old ticker responses fail original-claim continuity checks; feed histories differ; later action/share units unresolved",
            },
            {
                "source": "FRED/ALFRED",
                "status": "excluded",
                "url": "https://fred.stlouisfed.org/legal/",
                "reason": "official terms restrict machine-learning development/training",
            },
            {
                "source": "XLK/XLF/XLE",
                "status": "excluded from predictor extraction",
                "reason": "reserved independent validator lineages",
            },
        ],
    }
    save("source_rights_ledger.json", rights)
    # Static exportable research figure, not a product dashboard.
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    keys = [
        "return20",
        "log_risk20",
        "log_relative_volume20",
        "conditional_response_squared_error_shared_risk",
    ]
    labels = [
        "20-session return",
        "20-session log risk",
        "20-session log activity",
        "Factor-response error\n(shared risk)",
    ]
    fig, ax = plt.subplots(figsize=(9, 4.9))
    for kind, color, offset in (("ridge", "#28588c", -0.12), ("tree", "#b36018", 0.12)):
        records = paired[f"C_{kind}__vs__R_{kind}"]
        values = np.array(
            [100 * records[k]["relative_loss_reduction_b_over_a"] for k in keys]
        )
        bounds = (
            np.array([records[k]["paired_calendar_block_descriptive_95"] for k in keys])
            * 100
        )
        ax.errorbar(
            values,
            np.arange(4) + offset,
            xerr=np.maximum(0, np.c_[values - bounds[:, 0], bounds[:, 1] - values].T),
            fmt="o",
            capsize=3,
            color=color,
            label=kind.capitalize(),
        )
    ax.axvline(0, color="0.5", lw=1)
    ax.set_yticks(np.arange(4), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Error reduction from richer inputs (%) — positive is better")
    ax.set_title("R versus C on 93 held-out issuers, 179 historical issue dates")
    ax.legend(loc="lower right")
    fig.text(
        0.02,
        0.02,
        "Inspected 2023–2026 development; 1,000 paired resamples of 16 calendar blocks.\nDescriptive 95% intervals; neither a JEPA comparison nor independent confirmation.",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.25, bottom=0.22, right=0.97, top=0.88)
    fig.savefig(REPORT / "information_controls.png", dpi=180)
    fig.savefig(REPORT / "information_controls.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    worlds = ["stable", "correlation_shift", "nonlinear_environment_shift"]
    for j, (name, label, color) in enumerate(
        (
            ("market_only", "Market only", "#9c4e4e"),
            ("market_and_sector", "Market + sector", "#a67b25"),
            ("environment_conditional", "Plus environment interaction", "#397b68"),
        )
    ):
        vals = [physical[w][name]["annual_alert_probability"] * 100 for w in worlds]
        intervals = (
            np.array([physical[w][name]["annual_alert_wilson95"] for w in worlds]) * 100
        )
        pos = np.arange(3) + (j - 1) * 0.24
        ax.bar(pos, vals, width=0.22, label=label, color=color)
        ax.errorbar(
            pos,
            vals,
            yerr=np.c_[np.array(vals) - intervals[:, 0], intervals[:, 1] - vals].T,
            fmt="none",
            color="0.2",
            capsize=2,
        )
    ax.axhline(5, ls="--", color="0.4", lw=1)
    ax.set_xticks(
        np.arange(3),
        ["Stable functions", "Changed driver correlation", "Changed environment mean"],
    )
    ax.set_ylabel("Worlds with an annual alert (%)")
    ax.set_ylim(0, 100)
    ax.set_title(
        "Fixed company response functions: additional drivers reduce false alerts"
    )
    ax.legend(loc="upper left", fontsize=9)
    fig.text(
        0.03,
        0.02,
        "256 independent evaluation worlds per mechanism; unknown onset, Student-7 noise and changing volatility.\nWilson 95% intervals. Weak-excitation/missingness abstention and true-change failures are reported separately.",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.23, top=0.88, right=0.97, left=0.09)
    fig.savefig(REPORT / "environment_falsifiers.png", dpi=180)
    fig.savefig(REPORT / "environment_falsifiers.pdf")
    plt.close(fig)
    rows = []
    for name, label in zip(keys, labels, strict=True):
        rows.append(
            f"| {label.replace(chr(10), ' ')} | {gain(paired['C_ridge__vs__R_ridge'][name])} | {gain(paired['C_tree__vs__R_tree'][name])} |"
        )
    data_rows = []
    for fold in ("fit", "select", "calibrate", "development"):
        for group in support[fold]:
            q = support[fold][group]
            data_rows.append(
                f"| {fold} | {group} | {q['eligible_issuers']} | {q['eligible_canonical_security_rows']:,} | {q['eligible_issue_dates']} |"
            )
    time_rows = []
    for name, measure in profile["models"].items():
        time_rows.append(
            f"| {name} | {1000 * measure['median_optimizer_seconds']:.2f} | {1000 * measure['inference_seconds_32_assets']:.2f} | {measure['timed_updates']} |"
        )
    synthetic_rows = []
    for w in (
        "stable",
        "correlation_shift",
        "nonlinear_environment_shift",
        "issuer_equity_change",
        "hidden_sector_change",
        "nonlinear_company_change",
        "weak_excitation",
        "missingness",
    ):
        cells = []
        for r in ("market_only", "market_and_sector", "environment_conditional"):
            q = physical[w][r]
            cells.append(
                f"{percent(q['annual_alert_probability'])} / {percent(q['detection_fraction_all_worlds'])} / {percent(q['coverage'])}"
            )
        synthetic_rows.append(f"| {w} | " + " | ".join(cells) + " |")
    report = f"""# Information expansion: preparation ready for review

November 14, 2026. This is a new local private-development preparation package. It preserves the two sealed studies, their negative results and their deployment choices. It creates no new selected JEPA forecaster. The full candidate neural campaign has not run: five disposable timing cells made **600 optimizer updates**, then discarded their weights.

**Interpretation:** information effects and objective effects are separate; the old linear persistence gate is not a universal restriction. The richer view produces a measurable activity signal, while response improvements remain very small. The constructed tests expose environment confounding, but do not solve detection. A small matched objective trial is now reviewable; a large model or long campaign is not justified by these results.

## What was completed

- Versioned, physical C/R views for the original 32 securities and the separate 503-current-security/500-current-issuer development population; no normalized old features, old embeddings, through-2021 weights or validator ETF features.
- Accessions and masks for four core facts plus annual/quarter operating cash flow/assets and capex/assets, including compatible already-public YTD subtraction and evidence pointers.
- One canonical class per CIK for pooled fitting, transforms and teacher pools. All original-cohort CIKs excluded from broad fitting; all heldout and sibling lineages excluded from future conditions.
- Equal-support ridge and fixed-size nonlinear controls, a masks-only control, no-change exposure/risk/activity references, discounted exposure and recent shrinkage references. The authoritative results use the corrected missingness filter.
- Thirteen unknown-onset constructed mechanisms, 256 independent evaluation worlds each, with separately calibrated readouts, support/episodes/delay/uncertainty and explicit abstention.
- An executable shared daily learner, gradient/inference tests, optimizer and I/O measurements, a finite six-cell/five-seed proposed runner and matched frozen-head repair. The runner is **plan-validated, not a completed campaign**.

## Populations, calendars and effective support

The broad source is conditional on August current constituents. It cannot estimate historical-universe or delisted-company performance. It has 3,936 available source sessions after excluding 2021; all rolling state and fact carry reset over that gap. Of 292 assigned fit issuers, **278** supply eligible pre-2019 fit examples. The training controls use **112,110** eligible canonical issuer/date rows on **423 dates**, not 500 independent company histories on every date. Later development has 179 stride-five origins and 16 fixed 60-session calendar blocks. Stock counts do not multiply independent market regimes.

| Fold | Issuer split | Eligible issuers | Canonical rows | Issue dates |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(data_rows)}

The original 32-security benchmark retains its qualified capital/action/exit labels, with its own fit through 2015 and 2016 selection/calibration. Later development has only 57 origins; its issuer holdout is just one surviving eligible name. Do not generalize that tiny later holdout. The broad trial fits through 2018 and therefore **cannot** be presented as a 2017 transfer forecast. A benchmark-transfer trial would require independently rebuilt pre-2016 transforms and weights.

Broad folds: fit 2010–2018, selection 2019, calibration 2020, development 2023–completed August 2026 prefix; 2022 is warm-up only. Twenty future sessions plus the source lag are purged at fold ends. The last broad scored issue is July 23, 2026. All later dates are inspected development, not untouched confirmation. Source support before 2010 and the missing 2021 year are not fabricated.

## Information result on identical support

Positive numbers are relative mean-squared-error reduction from R versus C. Brackets are descriptive paired 95% calendar-block intervals on 93 held-out issuers and the same 179 dates. Each date has equal weight. All targets/eligibility are identical across contenders; individual target masks remain separate. The eight targets are reported in the machine-readable scorecards; this table does not choose a winner or replace the original validation rule.

| Target | Ridge | Fixed tree |
| --- | ---: | ---: |
{chr(10).join(rows)}

![Information gains](information_controls.png)

The activity gain is useful information evidence. It is not direction skill, a JEPA gain, a proper marginal forecast result or economic identity change. The richer tree's response gain is about 0.02%, with uncertainty spanning zero. Against carrying the old exposure forward, its equity-change MSE is worse by about 3.42%; a fixed 25% recent-exposure update improves that MSE about 2.27% and the conditional response error about 0.30% on the same later issuer holdout. These are different measurement domains from the archived studies and cannot be compared by raw score value.

The masks-only comparison, each added family's availability, and same-support availability-subset activity comparisons are included. In later fit-issuer development, 40,812 of 51,646 rows have dollar-volume/impact support and 50,435 have at least one cash-flow/capex family. Whole names remain present with missing flags. The richer inputs have not been shown to recover a persistent response shift.

## What the constructed worlds establish

Each cell below is **annual alert rate / detected within 90 sessions / monitoring coverage**. For the stable/environment-only/volatility/missingness worlds, an alert is a false company-relative change alert. In planted company-change worlds, annual alerts include alerts outside the 90-session detection window and are not sensitivity. The denominator is always all 256 worlds. Readouts never receive the change date. Thresholds were fixed on a separate 256-world stable calibration sample.

| World | Market only | Market + sector | Plus environment interaction |
| --- | ---: | ---: | ---: |
{chr(10).join(synthetic_rows)}

![Environment confounding](environment_falsifiers.png)

Changing correlation while keeping all true company coefficients fixed makes the restricted projection alert in 58.20% of worlds; observed-driver readouts bring that to 6.25% and 5.08%. A change in the mean of a declared nonlinear environment produces 85.94% alerts in the market-plus-sector linear readout and 5.47% when its interaction is supplied. That extra coordinate is known simulated information, not a discovered economic variable. The hidden-sector planted change is almost invisible in market-only monitoring but still detected within 90 sessions in only 50.78% of worlds by the two-driver readout. The nonlinear planted change remains difficult. Missingness and weak excitation cause abstention, not a successful zero-false-alert qualification. No trained neural detector was tested here.

## Exact follow-on computation and compute

The four primary cells are SUP-C, JEPA-C, SUP-R and JEPA-R; FIXED-C/R and identical fit/selection frozen-state ridge repair control auxiliary-task and head effects. Every cell uses the same 109,840 trainable-parameter encoder/head family, chronological samples, 32-issuer maximum pool, eight scored issuers, observable targets and future conditioning. The condition excludes the scored issuer's entire CIK; shared market future inputs enter only the detached training predictor. Issued `serve(history)` reads no future records, teacher or auxiliary branch. Perturbing those branches after a real optimizer update leaves issued outputs exactly unchanged.

The future teacher sees twenty returns and their observation flags, without old beta channels. SUP shares the same future peer conditioning and observable loss; JEPA adds the stated latent loss. This is a daily return-view adaptation of MC-JEPA's conditioning prior, not an OHLCV/minute reproduction or an original conditioning invention. The paper is [MC-JEPA](https://arxiv.org/abs/2611.13572). [STOCK-JEPA](https://arxiv.org/abs/2610.07006) uses a much wider commercial historical source; its sample count does not supply us free delisted histories.

| Profile cell | Median optimizer step (ms) | Issued 32-asset inference (ms) | Warmed timed steps |
| --- | ---: | ---: | ---: |
{chr(10).join(time_rows)}

Each cell also had 20 observable warm-up updates. Batch-cache construction for both C/R across 120 sampled dates took {profile["batch_cache_read_normalize_seconds"]:.3f} seconds. A six-cell/five-seed/2,000-step computation projects about **{60 * profile["proposed_6_cells_5_seeds_2000_steps_cpu_hours_compute_only"]:.1f} CPU minutes for optimizer work only**, on this small architecture. Full validation, all-row state export, head fitting, checkpoints, I/O and thermal/other-load effects are excluded. FIXED-C timing is extrapolated from the other five profiles. No T4 speedup was measured, and no GPU was used. Faster steps do not show sufficient capacity or convergence.

The proposed configuration has four fixed checkpoint opportunities, identical selection rules, 60,000 total bounded updates, a 1,800-second training wall-time guard and no background worker chain. Execution is disabled in the preparation config. The default runner validates hashes/plan without fitting. The candidate orchestration and full head-repair path have not been exercised end to end; their shared training computation was exercised by the actual profiles. The smoke trial would be exploratory, with all target families and failures reported; confirmatory effect/precision gates and independent future evidence must be registered separately before any confirmatory claim. Risk is the same issue-only estimate in every response comparison. Adaptive-risk or full scenario forecasts are separate tasks.

## Sources, repairs and remaining boundaries

- All 511 selected local SEC source files were checked against their CIK headers; {verification["qualified_fact_records"]:,} admitted records remain after byte/date filtering. Their original accepted timestamps and complete revision histories are unavailable. Filed-date-plus-one-exchange-session 18:00 New York is an approximate publication clock. Annual/quarter ratios, missing disclosures, publication age and fiscal-period age remain distinct.
- Dollar/share product overlap qualified 395 of 503 current names for the private dollar-volume proxy; failures/unmatched names are masked for those families. This is an overlap qualification, not proof of every later corporate action. Current vendor split-comparable prices are not split-adjusted again. All crossed OHLC candles are masked for affected quote/activity inputs while valid return endpoints remain separate. Exact affected rows are in `verification.json`.
- VIX and VIX3M are crosschecked against [Cboe historical files](https://www.cboe.com/tradable-products/vix/vix-historical-data), with each mismatch masked. [SEC source description](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). [FRED/ALFRED terms](https://fred.stlouisfed.org/legal/) exclude those sources from this ML branch. Public access does not imply redistribution or cloud permissions; the source-rights ledger records unresolved entitlements. No cloud upload occurred.
- The authorized Alpaca paper-account keys authenticated. Eight bounded historical-data GET probes plus one authentication check made no trading/subscription/account changes or purchases. [Official data plan documentation](https://docs.alpaca.markets/us/docs/about-market-data-api). SIP and IEX coverage differed. WFC/NOV overlapping closes matched exactly; some ETF closes differed. Responses also included old DTV/MEG keys beyond the benchmark's original-claim endpoints and concurrent FB/META bars that are **not identical**. Ticker reuse, aliasing or provider behavior remains unresolved. No Alpaca bar has entered the models; the source is useful for investigating later coverage, not automatic security continuity. [Historical-bars parameters](https://docs.alpaca.markets/us/reference/stockbars).
- The first observable control run incorrectly removed varying binary flags when their MAD was zero. It is preserved in `initial_controls_before_mask_filter_fix/`. The corrected version uses a fit-only standard-deviation fallback and reruns the exact same data, targets, model grid and folds. `observable_control_contract_v2.json` freezes the correction before those refits. Nothing was tuned on later score differences. Earlier SEC header/serialization failures and the optimizer reporting warning remain in the logs. A new sparse-calendar test caught a block end that could span the reserve gap; it was corrected before using the final uncertainty output.

## Verification and next review

**{verification["regression_tests"]} tests pass**; **8,928** prediction numbers replay, **288** equal-date scores and **18** closed-form ridge solutions independently agree; 24 constructed monitor series replay exactly. All sample hashes, physical-array hashes, fit-only issuer statistics, maturity purges, reserved-gap ancestry and original benchmark return-label checks pass. Both previous package seals pass. The new package has its own source snapshot and final manifest.

My recommendation is to review this package before launching the bounded six-cell comparison. Do not scale width/duration yet. The new target is defensibly different from v3.1: it represents future return views with strictly matched market conditioning, rather than copying slow packet betas into a teacher. Whether it helps remains an experiment. Persistent change needs independent disjoint future-window and economic corroboration; no financial identity-change claim is qualified. The archived EWMA deployment choice remains intact.

Read alongside `docs/proposals/2026-11-14-information-expansion/PROTOCOL.md`, `TARGET_AND_GRADIENTS.md`, the original design review and experiment configuration. These documents distinguish completed preparation, measured controls, unexecuted candidate code and remaining confirmation requirements.
"""
    (REPORT / "README.md").write_text(report)
    print(
        json.dumps(
            {
                "report": str(REPORT / "README.md"),
                "figures": 2,
                "source_and_population_ledgers": "written",
            }
        )
    )


if __name__ == "__main__":
    main()
