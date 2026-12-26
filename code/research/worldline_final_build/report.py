"""Consolidate every annual score and a single-seed calendar uncertainty report."""
from __future__ import annotations
import numpy as np
from .common import BUILD,read,save,utc


def main():
    from worldline_final.assessment import paired_uncertainty
    years = (2024,2025,2026)
    kinds = ("MARKET_JEPA","PCA_RIDGE","EWMA_ZERO_LOG","ZERO_ARITHMETIC")
    summaries = {}
    for year in years:
        fold = BUILD/"folds"/f"annual_{year}"
        assert (fold/"ASSESSMENT_COMPLETE.json").exists()
        summaries[str(year)] = {}
        for kind in kinds:
            summaries[str(year)][kind] = {}
            for calibration in ("raw","calibrated"):
                summaries[str(year)][kind][calibration] = {p.parent.name:read(p)
                    for p in sorted((fold/"assessment"/kind/calibration).glob("*/scorecard.json"))}
    save(BUILD/"annual_scorecards.json",{"at":utc(),"years":summaries,"every_year_and_role_retained":True,
         "new_SUP_comparison":False,"serving_in_sample_performance_not_used_as_research_result":True,
         "scope":"development-informed retrospective annual walk-forward; single frozen seed per year"})
    uncertainty = {}
    for calibration in ("raw","calibrated"):
        uncertainty[calibration] = {}
        for role in ("fit","issuer_validation","issuer_holdout","protected_original_cohort"):
            arrays = {kind:[] for kind in kinds}
            sessions = []
            for year in years:
                fold = BUILD/"folds"/f"annual_{year}"
                source = np.asarray(read(BUILD/"bundles"/f"annual_{year}_market_jepa"/"inputs/source.json")["sessions"]) if (BUILD/"bundles"/f"annual_{year}_market_jepa"/"inputs/source.json").exists() else None
                if source is None:
                    from .common import SOURCE
                    source = np.asarray(read(SOURCE/"manifest.json")["sessions"])
                issue = np.load(fold/"data/development/issue.npy")
                dates = np.unique(issue)
                sessions.extend(source[dates].tolist())
                for kind in kinds:
                    arrays[kind].append(np.load(fold/"assessment"/kind/calibration/role/"daily_losses.npy"))
            arrays = {kind:np.concatenate(value)[None] for kind,value in arrays.items()}
            uncertainty[calibration][role] = {}
            for block in (21,63,126):
                result = paired_uncertainty(arrays["MARKET_JEPA"],{k:v for k,v in arrays.items() if k!="MARKET_JEPA"},
                                            sessions,repetitions=5000,block=block,seed=171174)
                result["single_seed_warning"] = "Only calendar uncertainty is estimable; seed resampling is degenerate with one retained seed"
                result["confirmatory_claim"] = False
                uncertainty[calibration][role][str(block)] = result
    save(BUILD/"annual_calendar_uncertainty.json",uncertainty)


if __name__=="__main__":
    main()
