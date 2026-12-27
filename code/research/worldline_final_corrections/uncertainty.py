"""Paired calendar uncertainty; no new neural seed or pristine-test claim."""
from __future__ import annotations
import numpy as np
from .common import BASE,BUILD,read,save,utc


def main():
    from worldline_final.assessment import calendar_indices
    comparisons=[("JEPA_COMBINED","JEPA_ORIGINAL"),("JEPA_COMBINED","PCA_SOURCE_ONLY"),
                 ("JEPA_HEAD_ONLY","JEPA_ORIGINAL"),("JEPA_SOURCE_ONLY","JEPA_ORIGINAL"),
                 ("PCA_SOURCE_ONLY","PCA_ORIGINAL")]
    source=read(BASE/"refreshed_source/manifest.json")
    sessions=np.asarray(source["sessions"])
    dates=np.concatenate([sessions[np.unique(np.load(BASE/"folds"/f"annual_{year}"/"data/development/issue.npy"))]
                          for year in (2024,2025,2026)])
    result={}
    with np.load(BUILD/"forecast_daily.npz") as store:
        for role in ("fit","issuer_validation","issuer_holdout","protected_original_cohort"):
            arrays={variant:np.concatenate([store[f"annual_{year}__{variant}__{role}"] for year in (2024,2025,2026)])
                    for variant in set(v for pair in comparisons for v in pair)}
            result[role]={}
            for block in (21,63,126):
                rng=np.random.default_rng(171180)
                draws={pair:[] for pair in comparisons}
                for first in range(0,5000,64):
                    count=min(64,5000-first)
                    indexes=np.array([calendar_indices(dates,block,rng) for _ in range(count)])
                    values={k:np.nanmean(v[indexes],axis=1).mean(axis=-1) for k,v in arrays.items()}
                    for pair in comparisons:
                        a,b=pair
                        assert np.array_equal(np.isfinite(arrays[a]),np.isfinite(arrays[b]))
                        draws[pair].append((values[b]-values[a])/values[b])
                result[role][str(block)]={}
                for pair,value in draws.items():
                    a,b=pair
                    aa,bb=[float(np.nanmean(arrays[key],axis=0).mean()) for key in pair]
                    distribution=np.concatenate(value)
                    result[role][str(block)][a+"_vs_"+b]={"candidate_score":aa,"control_score":bb,
                        "relative_gain":(bb-aa)/bb,"CI95":np.quantile(distribution,[.025,.975]),
                        "CI99":np.quantile(distribution,[.005,.995]),"paired_dates":len(dates),"repetitions":5000}
    save(BUILD/"CALENDAR_UNCERTAINTY.json",{"at":utc(),"roles":result,"blocks":[21,63,126],
         "seed":171180,"scope":"descriptive, inspected annual development; one frozen seed per annual fit; calendar uncertainty only",
         "model_choice_from_results":False,"scientific_superiority_established":False})


if __name__=="__main__":main()
