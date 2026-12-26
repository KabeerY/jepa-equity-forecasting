"""Corrected-release clocks, numerical parity, attribution and portability checks."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from .common import BASE,BUILD,M6,PROJECT,read,save,sha,utc
from .mean import fit_mean,fit_scale,recenter


def main():
    from .inference import Forecaster
    from .monitor import ResponseMonitor,episodes
    from .m6_campaign import emitted
    from .service import create_app
    from fastapi.testclient import TestClient
    root=BUILD/"delivery"
    registry=read(root/"registry.json")
    first=root/registry["models"][registry["aliases"]["jepa"]]
    sys.path.insert(0,str(first/"app"))
    # A known convex optimum, equal-date weighting and strict exclusion of holdouts.
    n=128
    d={"issue":np.repeat(np.arange(64),2),"role":np.tile(["fit","issuer_holdout"],64),
       "target_mask":np.ones((n,3),bool),"target":np.full((n,3),.009)}
    j=(np.full((n,3,2),.5),np.full((n,3,2),.03),np.full((n,3,2),.01))
    p=(np.ones((n,3,1)),np.zeros((n,3,1)),np.full((n,3,1),.01))
    alpha,_=fit_mean(d,j,p)
    np.testing.assert_allclose(alpha,.3,atol=1e-9)
    poisoned=copy.deepcopy(d);poisoned["target"][d["role"]=="issuer_holdout"]=1000
    np.testing.assert_array_equal(fit_mean(poisoned,j,p)[0],alpha)
    scaled_d=copy.deepcopy(d);scaled_d["target"]*=7
    scaled_j=(j[0],j[1]*7,j[2]*7);scaled_p=(p[0],p[1]*7,p[2]*7)
    np.testing.assert_allclose(fit_mean(scaled_d,scaled_j,scaled_p)[0],alpha,atol=1e-9)
    centered=recenter(j,p,alpha)
    np.testing.assert_allclose((centered[0]*centered[1]).sum(-1),.009,atol=1e-14)
    np.testing.assert_array_equal(centered[0],j[0]);np.testing.assert_array_equal(centered[2],j[2])
    scale,_=fit_scale(d,centered)
    assert ((.5<=scale)&(scale<=3)).all()
    models={alias:Forecaster(root/registry["models"][key]) for alias,key in registry["aliases"].items()}
    expected_alpha=np.asarray(read(BUILD/"calibration/serving/HYBRID_SOURCE.json")["alpha"])
    np.testing.assert_array_equal(models["hybrid"].alpha,expected_alpha)
    for name in ("annual_2024","annual_2025","annual_2026","serving"):
        for path in (BUILD/"calibration"/name).glob("*.json"):
            cal=read(path)
            assert cal["heldout_rows_used"]==0
            assert all(x["dates"]>=63 for x in cal["scale_fit"])
            assert all(0<=a<=1 for a in cal["alpha"])
            if name=="serving":assert cal["last_label_maturity"]<="2026-11-16"
            else:
                year=name[-4:]
                assert cal["last_label_maturity"]<year+"-01-01"
    issues=np.load(BASE/"folds/serving/data/calibrate/issue.npy")
    assets=np.load(BASE/"folds/serving/data/calibrate/asset.npy")
    replays=[]
    expected={}
    for alias,kind in (("jepa","MARKET_JEPA"),("pca","PCA_RIDGE")):
        with np.load(BUILD/"source_replay/serving"/kind/"calibrate.npz") as store:
            expected[alias]=tuple(store[k] for k in ("weights","location","scale"))
        for row in (0,len(issues)//2,len(issues)-1):
            params,_=models[alias]._parameters(int(issues[row]),np.array([assets[row]]),None)
            for a,b in zip(params,expected[alias]):np.testing.assert_allclose(a[0],b[row],atol=2e-7,rtol=2e-5)
        replays.append(alias)
    hybrid_expected=recenter(expected["jepa"],expected["pca"],expected_alpha)
    for row in (0,len(issues)//2,len(issues)-1):
        params,_=models["hybrid"]._parameters(int(issues[row]),np.array([assets[row]]),None)
        for a,b in zip(params,hybrid_expected):np.testing.assert_allclose(a[0],b[row],atol=2e-7,rtol=2e-5)
    eligibility={}
    for alias,model in models.items():
        all_names={p["ticker"]:p for p in model.predict_all()}
        one=model.predict_one("WFC")
        eligibility[alias]=sum(p["status"]=="forecast_available" for p in all_names.values())
        for a,b in zip(one["marginal_forecasts"],all_names["WFC"]["marginal_forecasts"]):
            for label in ("raw","calibrated"):
                for key in a[label]:np.testing.assert_allclose(a[label][key],b[label][key],atol=2e-5,rtol=2e-5)
        assert not one["nominal_usd_targets_available"]
        if alias=="hybrid":
            assert one["model_kind"]=="JEPA_PCA_MEAN_SHRINK" and len(one["model_components"])==2
            assert "not enforced" in one["conditional_marginal_coherence"]
        save(BUILD/"replays"/(alias+"_WFC_latest.json"),one)
    # Same-source conditional mean is deliberately unchanged by marginal recentering.
    scenario={"horizon_sessions":20,"standardized_query":[0]*6}
    a=models["jepa"].predict_one("WFC",scenario=scenario)
    b=models["hybrid"].predict_one("WFC",scenario=scenario)
    np.testing.assert_array_equal(a["conditional_response"]["conditional_mean_log_capital_return"],b["conditional_response"]["conditional_mean_log_capital_return"])
    earlier=models["jepa"].predict_one("WFC","2026-05-20")
    assert "calibrated" not in earlier["marginal_forecasts"][0]
    try:models["hybrid"].predict_one("WFC","2026-05-20")
    except ValueError as error:assert "unavailable_at_issue" in str(error)
    else:raise AssertionError("Past issue received a future-fitted mean")
    # No later numeric inputs may be read, including by the independent monitor.
    model=models["jepa"]
    cutoff=model.source.issue_index("2026-05-20")
    monitor_before=ResponseMonitor(model).analyze("WFC","2026-05-20")
    class NoFuture:
        def __init__(self,value):self.value,self.shape=value,value.shape
        def __getitem__(self,index):
            first=index[0] if isinstance(index,tuple) else index
            assert np.all(np.arange(self.shape[0])[first]<=cutoff),"Future numeric read"
            return self.value[index]
    model.source.arrays={key:NoFuture(value) for key,value in model.source.arrays.items()}
    model.source.prior=model.source.arrays["prior"]
    assert model.predict_one("WFC","2026-05-20")==earlier
    assert ResponseMonitor(model).analyze("WFC","2026-05-20")==monitor_before
    with np.load(M6/"calibration/stable_000.npz") as stored:
        for threshold in (.5,.75,.9,.95,.99,.995):
            assert episodes(stored["times"],stored["BOCPD__score"],stored["BOCPD__allowed"],threshold)==emitted(stored["times"],stored["BOCPD__score"],stored["BOCPD__allowed"],threshold)
    with TestClient(create_app(root/"registry.json")) as client:
        assert len(client.get("/models").json())==3
        assert client.post("/predict-one",json={"ticker":"WFC"}).status_code==400
        for alias,key in registry["aliases"].items():
            response=client.post("/predict-one",json={"model_id":key,"ticker":"WFC"})
            assert response.status_code==200 and response.json()["model_id"]==key
        key=registry["aliases"]["hybrid"]
        assert client.post("/predict-one",json={"model_id":key,"ticker":"WFC","as_of":"2026-05-20"}).status_code==422
        assert client.post("/predict-one",json={"model_id":key,"ticker":"WFC","scenario":{"horizon_sessions":5,"standardized_query":[0]*6}}).status_code==422
        assert client.post("/predict-one",json={"model_id":key,"ticker":"WFC","scenario":{"horizon_sessions":20,"standardized_query":[100]*6}}).status_code==422
        monitor=client.post("/monitor",json={"model_id":key,"ticker":"WFC"})
        assert monitor.status_code==200 and monitor.json()["monitor_version"]=="worldline_final_m6_v3"
        assert not monitor.json()["monitor_qualification"] and not monitor.json()["confirmed_identity_migration"]
    with tempfile.TemporaryDirectory() as temporary:
        for alias in ("jepa","pca","hybrid"):
            output=Path(temporary)/(alias+".json")
            subprocess.run([str(PROJECT/".venv/bin/python"),"-I",str(root/"predict.py"),"--model",alias,
                            "--ticker","WFC","--output",str(output)],cwd=temporary,check=True,timeout=60)
            assert read(output)[0]["model_id"]==registry["aliases"][alias]
    for path in (root/"models").glob("*/model.pt"):
        assert sha(path)==sha(BASE/"folds/serving/model.pt")
    for path in (root/"models").glob("*/reference.npz"):
        assert sha(path)==sha(BASE/"folds/serving/reference.npz")
    save(BUILD/"RELEASE_VERIFICATION.json",{"at":utc(),"source_replays":replays,"hybrid_raw_parameter_parity":True,
         "mean_convex_optimum_and_scale_invariance":True,"holdout_targets_denied":True,
         "one_all_parity":True,"eligibility":eligibility,"calibrator_clocks_and_future_mean_withheld":True,
         "inference_and_M6_future_reads_denied":True,"conditional_head_unchanged_and_coherence_disclosed":True,
         "runtime_calibration_episode_parity":True,"three_explicit_HTTP_and_isolated_CLI_models":True,
         "base_weights_unchanged":True,"M6_v3_qualification":False,"neural_updates":0})
    print("Corrected source, mean, M6, clocks, CLI/API and three-model replay checks passed",flush=True)


if __name__=="__main__":main()
