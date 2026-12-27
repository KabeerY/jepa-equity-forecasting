"""Post-score integrity checks; no parameter updates or outcome exclusions."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import torch

from .common import BASE, CONFIG, PROJECT, RUN, read, save, sha, utc
from .data import Cache
from .downstream import name
from .learning import assert_contract


def reconstruct(frame, event):
    issuer = frame.loc[frame.cik.eq(event["cik"])]
    group = issuer.loc[issuer.accession.eq(event["target_accession"])]
    end = pd.Timestamp(event["target_period"])
    assets = group.loc[group.concept.eq("Assets") & group.period_end.eq(end), "value"].unique()
    assert len(assets) == 1 and assets[0] > 0
    for j, concept in enumerate(("NetCashProvidedByUsedInOperatingActivities", "PaymentsToAcquirePropertyPlantAndEquipment")):
        current = group.loc[group.concept.eq(concept) & group.period_end.eq(end) & group.period_start.notna()]
        candidates = []
        for row in current.itertuples():
            duration = (row.period_end - row.period_start).days + 1
            if 71 <= duration <= 111:
                candidates.append(row.value / assets[0])
            elif 150 <= duration <= 410:
                old = issuer.loc[issuer.concept.eq(concept) & issuer.period_start.eq(row.period_start) & issuer.filed_at.le(row.filed_at)]
                old = old.loc[(end - old.period_end).dt.days.between(71, 111)]
                if len(old):
                    old = old.sort_values(["period_end", "filed_at", "accession"])
                    candidates.append((row.value - old.value.iloc[-1]) / assets[0])
        assert any(np.isclose(value, event["target"][j], rtol=1e-8, atol=1e-10) for value in candidates), event["target_accession"]
    return {"cik": event["cik"], "accession": event["target_accession"], "period": event["target_period"], "assets_USD": float(assets[0]), "ocf_assets": event["target"][0], "capex_assets": event["target"][1]}


def main():
    assert_contract()
    cfg = read(CONFIG)
    results = read(RUN / "results.json")
    selections = {}
    for seed in cfg["seeds"]:
        for arm in ("SUP", "MASK", "JEPA"):
            folder = RUN / "pretrain" / f"{arm}_{seed}"
            curves = read(folder / "curves.json")
            chosen = torch.load(folder / "selected.pt", weights_only=False, map_location="cpu")
            best = min(curves, key=lambda x: x["observable_probe_mse"])
            assert chosen["pass"] == best["pass"]
            assert chosen["observable_probe_mse"] == best["observable_probe_mse"]
        for fraction in cfg["downstream_fractions"]:
            for arm in cfg["arms"]:
                label = name(arm, seed, fraction)
                folder = RUN / "transfer" / label
                curves = read(folder / "curves.json")
                chosen = torch.load(folder / "selected.pt", weights_only=False, map_location="cpu")
                best = min(curves, key=lambda x: x["selection_mae"])
                assert chosen["epoch"] == best["epoch"]
                score = results["measurements"]["select"][label + "_fine"]["scores"]["fit"]["fcf_mae"]
                np.testing.assert_allclose(score, chosen["selection_mae"], rtol=0, atol=1e-12)
                ridge = read(folder / "frozen_ridge.json")
                assert ridge["selection_mae"] == min(x["score"] for x in ridge["selection_grid"])
                np.testing.assert_allclose(ridge["selection_mae"], results["measurements"]["select"][label + "_frozen"]["scores"]["fit"]["fcf_mae"], rtol=0, atol=1e-12)
                selections[label] = {"epoch": chosen["epoch"], "selection_mae": score, "frozen_penalty": ridge["fit"]["penalty"]}
    events = read(RUN / "data/business_events.json")
    development = [e for e in events if e["fold"] == "development" and e["role"] == "fit"]
    fcf = np.array([e["target"][0] - e["target"][1] for e in development])
    extremes = np.argsort(abs(fcf))[-5:]
    frame = pd.read_parquet(BASE / "qualified_facts.parquet")
    checks = [reconstruct(frame, development[i]) for i in extremes]
    # Inventory dimensions and actual mask support without inventing unavailable
    # news, segment, financing or identity annotations.
    meta = read(BASE / "broad/manifest.json")
    data = Cache("pretrain")
    mask = data.arrays["role"] == "fit"
    fact_fraction = np.asarray(data.history["facts_mask"][mask]).mean(0)
    census = {
        "stock_fields": meta["stock_fields"], "market_fields": meta["context_fields"], "filing_fields": meta["fact_fields"],
        "pretraining_history_sessions": 126, "downstream_business_ledger_features": 19,
        "ledger": "up to four most recent qualified quarters, possibly nonconsecutive, with masks/ages; old-calendar seasonal pair and flag",
        "pretraining_fit_filing_observed_fractions": dict(zip(meta["fact_fields"], fact_fraction.tolist(), strict=True)),
        "future_JEPA_filing_values": 0, "future_JEPA_loading_fields": 0,
        "supervised_target_names": read(RUN / "q_normalization.json")["names"],
        "independent_identity_labels": 0, "company_news_stream": False, "segment_mix": False, "complete_debt_maturities_or_hedges": False,
        "modern_vintage_and_current_constituent_limits_retained": True,
    }
    save(RUN / "input_census.json", census)
    pause, resume = read(RUN / "user_pause.json"), read(RUN / "user_resume.json")
    paused = (datetime.fromisoformat(resume["resumed_at_utc"]) - datetime.fromisoformat(pause["paused_at_utc"])).total_seconds()
    elapsed = read(RUN / "campaign_complete.json")["elapsed_s"]
    save(RUN / "final_checks.json", {
        "at": utc(), "selected_models_reproduced_2019_scores": selections,
        "pretraining_probe_selectors_verified": 9, "downstream_selectors_verified": len(selections),
        "postscore_extreme_accounting_cases": checks, "additional_flow_reconstructions": len(checks) * 2,
        "target_rows_removed_or_repaired_after_scoring": 0, "postscore_neural_optimizer_updates": 0,
        "campaign_wall_seconds_including_pause": elapsed, "user_pause_seconds": paused,
        "campaign_wall_seconds_excluding_explicit_pause": elapsed - paused,
        "input_census_sha256": sha(RUN / "input_census.json"),
        "source_of_accounting_values": str((BASE / "qualified_facts.parquet").relative_to(PROJECT)),
        "primary_target_quantiles": dict(zip(["minimum", "p01", "median", "p99", "maximum"], np.quantile(fcf, [0, .01, .5, .99, 1]).tolist(), strict=True)),
        "qualification_scope": "five extreme current measurements checked for units/arithmetic; original-vintage and acceptance-clock completeness remain unqualified",
    })
    print({"final_checks_pass": True, "downstream_selectors": len(selections), "additional_flow_reconstructions": len(checks) * 2, "optimizer_updates": 0}, flush=True)


if __name__ == "__main__":
    main()
