"""Frozen-weight, past-calibration mean repair and explicit source/head ablations."""
from __future__ import annotations
from pathlib import Path
import math
import sys
import numpy as np
from scipy.special import ndtr,logsumexp
from .common import BASE,BUILD,PROJECT,REVIEW,read,save,sha,utc
from .mean import fit_mean,fit_scale,recenter,scaled,crps
from .source import DESTINATION


def data(folder):
    return {name:np.load(folder/(name+".npy"),mmap_mode="r") for name in ("issue","asset","role","target","target_mask")}


def parameters(path):
    with np.load(path,allow_pickle=False) as stored:
        return tuple(np.asarray(stored[k],float) for k in ("weights","location","scale"))


def source_replay(name,kind,fold,old):
    from worldline_final_build.inference import Forecaster
    from worldline_final_build.inputs import InputSnapshot
    path=BUILD/"source_replay"/name/kind/(fold+".npz")
    if path.exists():return parameters(path)
    folder=BASE/"folds"/name
    original=data(folder/"data"/fold)
    first=read(DESTINATION/"audit.json")["restored_dates"][0]
    sessions=np.asarray(read(DESTINATION/"source.json")["sessions"])
    changed=original["issue"]>=int(np.searchsorted(sessions,first))
    result=tuple(p.copy() for p in old)
    if changed.any():
        directory=BASE/("delivery/models" if name=="serving" else "bundles")/(name+"_"+kind.lower())
        sys.path.insert(0,str(directory/"app"))
        predictor=Forecaster(directory)
        predictor.source=InputSnapshot(DESTINATION,predictor.normal)
        for issue in np.unique(original["issue"][changed]):
            ids=np.flatnonzero(changed&(original["issue"]==issue))
            for start in range(0,len(ids),256):
                rows=ids[start:start+256]
                value,_=predictor._parameters(int(issue),np.asarray(original["asset"][rows]),None)
                for target,block in zip(result,value):target[rows]=block
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,weights=result[0],location=result[1],scale=result[2])
    save(path.with_suffix(".json"),{"at":utc(),"changed_origin_rows_replayed":int(changed.sum()),
         "source_manifest_sha256":sha(DESTINATION/"manifest.json"),"new_optimizer_updates":0,
         "known_inputs_only":True,"label_values_used_by_runtime":False})
    return result


def calibrator(name,variant,cal,jepa,pca,sessions):
    path=BUILD/"calibration"/name/(variant+".json")
    if path.exists():return read(path)
    alpha,mean_records=(fit_mean(cal,jepa,pca) if variant.startswith("HYBRID") else (np.ones(3),[]))
    base=(recenter(jepa,pca,alpha) if variant.startswith("HYBRID") else jepa)
    factors,scale_records=fit_scale(cal,base)
    maturity=[]
    for j,h in enumerate((1,5,20)):
        mask=np.isin(cal["role"],["fit","issuer_validation"])&cal["target_mask"][:,j]
        maturity.append(str(sessions[int((cal["issue"][mask]+h).max())]))
    result={"at":utc(),"alpha":alpha,"scale_multipliers":factors,"mean_fit":mean_records,"scale_fit":scale_records,
            "last_label_maturity":max(maturity),"qualified":True,"horizons":[1,5,20],
            "variant":variant,"roles":["fit","issuer_validation"],"heldout_rows_used":0,
            "mean_objective":"equal-date CRPS of raw frozen JEPA mixture; three bounded alpha; then NLL scale",
            "source_version":"primary_vix3m_v2" if variant.endswith("SOURCE") else "original_v1_source",
            "conditional_head_changed":False,"neural_updates":0}
    if name!="serving":
        first_issue=int(np.load(BASE/"folds"/name/"data/development/issue.npy").min())
        assert result["last_label_maturity"]<sessions[first_issue]
    else:
        assert result["last_label_maturity"]<=sessions[-1]
    save(path,result)
    return read(path)


def metrics(y,params):
    w,mu,sd=params
    z=(y[...,None]-mu)/sd
    cdf=(w*ndtr(z)).sum(-1)
    up=(w*ndtr(mu/sd)).sum(-1)
    result={"CRPS":crps(y,params),"NLL":-logsumexp(np.log(w)-np.log(sd)-.5*np.log(2*np.pi)-.5*z*z,axis=-1),
            "coverage80":((cdf>=.1)&(cdf<=.9)).astype(float),"direction_Brier":(up-(y>0))**2,
            "direction_accuracy":((up>=.5)==(y>0)).astype(float),
            "MAE_mean_log_return":np.abs((w*mu).sum(-1)-y)}
    quantiles=[]
    for probability in (.1,.5,.9):
        lo,hi=(mu-12*sd).min(-1),(mu+12*sd).max(-1)
        for _ in range(44):
            mid=(lo+hi)/2
            below=(w*ndtr((mid[...,None]-mu)/sd)).sum(-1)<probability
            lo,hi=np.where(below,mid,lo),np.where(below,hi,mid)
        quantiles.append((lo+hi)/2)
    result["MAE_median_log_return"]=np.abs(quantiles[1]-y)
    result["interval80_width_log_return"]=quantiles[2]-quantiles[0]
    return result


def reduce(data_,values,reference):
    dates,inverse=np.unique(data_["issue"],return_inverse=True)
    reports,daily={},{}
    for role in np.unique(data_["role"]):
        report,columns={},[]
        for j,h in enumerate((1,5,20)):
            mask=(data_["role"]==role)&data_["target_mask"][:,j]
            ids=np.flatnonzero(mask)
            count=np.bincount(inverse[ids],minlength=len(dates))
            by_h={"outcomes":len(ids),"dates":int((count>0).sum())}
            for key,array in values.items():
                assert np.isfinite(array[ids,j]).all(),(key,role,h)
                total=np.bincount(inverse[ids],weights=array[ids,j],minlength=len(dates))
                avg=np.divide(total,count,out=np.full(len(dates),np.nan),where=count>0)
                by_h[key]=float(np.nanmean(avg))
                if key=="CRPS":columns.append(avg/reference[j])
            report[str(h)]=by_h
        matrix=np.column_stack(columns)
        reports[str(role)]={"forecast_score":float(np.nanmean(matrix,axis=0).mean()),"horizons":report}
        daily[str(role)]=matrix
    return reports,daily


def freeze():
    path=BUILD/"HEAD_PROTOCOL.json"
    files=[Path(__file__),Path(__file__).with_name("mean.py"),Path(__file__).with_name("source.py")]
    if path.exists():
        for relative,digest in read(path)["implementation"].items():assert sha(PROJECT/relative)==digest
        return
    save(path,{"at":utc(),"implementation":{str(p.relative_to(PROJECT)):sha(p) for p in files},
         "source_manifest_sha256":sha(DESTINATION/"manifest.json"),"architecture_and_weights_frozen":True,
         "alpha_fit":"three horizon-wise convex raw-mixture CRPS fits, equal-date lawful calibration roles only, alpha in [0,1]",
         "alpha_solver":"analytic monotone derivative, boundaries or brentq xtol=1e-10; no grid or heldout selection",
         "scale_fit":"same [0.5,3] equal-date NLL after mean fixed, xatol=1e-7, bounds and 1 checked",
         "annual_dates_and_masks":"original fold calibration; only matured labels; no holdout or protected roles",
         "serving_dates":"original 126 matured origins; no SEC/price/security repairs beyond qualified VIX term",
         "evaluation":"every annual year and role; development-informed, one fixed neural seed; no new scientific superiority claim",
         "comparisons":["original","source-only","head-only","combined","fixed PCA mean diagnostic","zero-mean diagnostic","full PCA"],
         "monthly_recalibration":"review diagnostic retained; not promoted",
         "promotion":"existing JEPA and PCA remain explicit; combined is explicitly JEPA+PCA, with fitted parameters selected only on calibration, never hidden fallback",
         "automatic_retraining_or_next_experiment":False})


def main():
    assert (DESTINATION/"QUALIFIED.json").exists()
    freeze()
    sessions=np.asarray(read(DESTINATION/"source.json")["sessions"])
    summaries,daily_store={},{}
    for name in ("annual_2024","annual_2025","annual_2026","serving"):
        folder=BASE/"folds"/name
        cal=data(folder/"data/calibrate")
        oldj=parameters(folder/"assessment/MARKET_JEPA/calibrate_predictions.npz")
        oldp=parameters(folder/"assessment/PCA_RIDGE/calibrate_predictions.npz")
        newj=source_replay(name,"MARKET_JEPA","calibrate",oldj)
        newp=source_replay(name,"PCA_RIDGE","calibrate",oldp)
        originalj=read(folder/"assessment/MARKET_JEPA/calibration.json")["scale_multipliers"]
        originalp=read(folder/"assessment/PCA_RIDGE/calibration.json")["scale_multipliers"]
        head=calibrator(name,"HYBRID_ORIGINAL",cal,oldj,oldp,sessions)
        combined=calibrator(name,"HYBRID_SOURCE",cal,newj,newp,sessions)
        sourcej=calibrator(name,"JEPA_SOURCE",cal,newj,newp,sessions)
        sourcep=calibrator(name,"PCA_SOURCE",cal,newp,newp,sessions)
        eval_fold="development" if name!="serving" else "calibrate"
        evaluate=data(folder/"data"/eval_fold)
        if name!="serving":
            oldj=parameters(folder/"assessment/MARKET_JEPA/development_predictions.npz")
            oldp=parameters(folder/"assessment/PCA_RIDGE/development_predictions.npz")
            newj=source_replay(name,"MARKET_JEPA","development",oldj)
            newp=source_replay(name,"PCA_RIDGE","development",oldp)
        jmean=(oldj[0]*oldj[1]).sum(-1,keepdims=True)
        variants={"JEPA_ORIGINAL":scaled(oldj,originalj),"PCA_ORIGINAL":scaled(oldp,originalp),
             "JEPA_SOURCE_ONLY":scaled(newj,sourcej["scale_multipliers"]),
             "PCA_SOURCE_ONLY":scaled(newp,sourcep["scale_multipliers"]),
             "JEPA_HEAD_ONLY":scaled(recenter(oldj,oldp,head["alpha"]),head["scale_multipliers"]),
             "JEPA_COMBINED":scaled(recenter(newj,newp,combined["alpha"]),combined["scale_multipliers"]),
             "JEPA_PCA_MEAN_DIAGNOSTIC":scaled(recenter(oldj,oldp,[0,0,0]),originalj),
             "JEPA_ZERO_MEAN_DIAGNOSTIC":scaled((oldj[0],oldj[1]-jmean,oldj[2]),originalj)}
        reference=np.asarray(read(folder/"target_normalization.json")["crps_reference"])
        summaries[name]={"calibrators":{"head":head,"combined":combined,"jepa_source":sourcej,"pca_source":sourcep},
                         "scores":{},"evaluation_scope":"retrospective inspected history" if name!="serving" else "calibration in-sample diagnostic; no current heldout claim"}
        for variant,params in variants.items():
            report,daily=reduce(evaluate,metrics(evaluate["target"],params),reference)
            summaries[name]["scores"][variant]=report
            for role,array in daily.items():daily_store[name+"__"+variant+"__"+role]=array
        if name!="serving":
            for variant,kind in (("JEPA_ORIGINAL","MARKET_JEPA"),("PCA_ORIGINAL","PCA_RIDGE")):
                for role,result in summaries[name]["scores"][variant].items():
                    expected=read(folder/"assessment"/kind/"calibrated"/role/"scorecard.json")
                    assert abs(result["forecast_score"]-expected["forecast_score"])<2e-7
        save(BUILD/"head_progress.json",{"at":utc(),"completed_fold":name})
        print({"head_and_source_evaluation_complete":name,"alpha":combined["alpha"]},flush=True)
    np.savez_compressed(BUILD/"forecast_daily.npz",**daily_store)
    save(BUILD/"FORECAST_RESULTS.json",{"at":utc(),"folds":summaries,"protocol_sha256":sha(BUILD/"HEAD_PROTOCOL.json"),
         "neural_updates":0,"source_head_effects_separated":True,"all_years_and_roles_preserved":True,
         "monthly_recalibration_diagnostic_preserved_at":str(REVIEW/"forecast_diagnostics.json")})


if __name__=="__main__":main()
