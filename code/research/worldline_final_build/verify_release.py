"""Release verification against saved annual outputs and isolated runtime entrypoints."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from .common import BUILD,M6,PROJECT,read,save,sha,utc


def main():
    root = BUILD/"delivery"
    registry = read(root/"registry.json")
    first = root/next(iter(registry["models"].values()))
    sys.path.insert(0,str(first/"app"))
    from .inference import Forecaster,summaries
    from .service import create_app
    from .ledger import record_issue,matured_surprise
    from .monitor import ResponseMonitor,confirmation,episodes
    from .m6_campaign import emitted
    from .changepoint import ConditionalBOCPD,prior_from_history
    from fastapi.testclient import TestClient

    actual = summaries(np.ones((1,1,1)),np.zeros((1,1,1)),np.full((1,1,1),.2))
    np.testing.assert_allclose(actual["mean_capital_return"],np.expm1(.02),atol=1e-14)
    np.testing.assert_allclose(actual["probability_up"],.5,atol=1e-14)
    assert actual["capital_return_p10"].item()<actual["capital_return_p50"].item()<actual["capital_return_p90"].item()
    replays = []
    for name in ("annual_2024","annual_2025","annual_2026","serving"):
        for kind in ("MARKET_JEPA","PCA_RIDGE"):
            folder = (root/"models" if name=="serving" else BUILD/"bundles")/(name+"_"+kind.lower())
            model = Forecaster(folder)
            fold = BUILD/"folds"/name
            data_name = "calibrate" if name=="serving" else "development"
            issue = np.load(fold/"data"/data_name/"issue.npy")
            asset = np.load(fold/"data"/data_name/"asset.npy")
            expected = np.load(fold/"assessment"/kind/(data_name+"_predictions.npz"))
            errors = []
            for row in (0,len(issue)//2,len(issue)-1):
                parameters,_ = model._parameters(int(issue[row]),np.array([asset[row]]),None)
                for key,value in zip(("weights","location","scale"),parameters):
                    reference = expected[key][row]
                    np.testing.assert_allclose(value[0],reference,rtol=2e-5,atol=2e-7)
                    errors.append(float(np.max(np.abs(value[0]-reference))))
            expected.close()
            replays.append({"model_id":model.meta["model_id"],"three_issue_replays":True,"max_absolute_parameter_error":max(errors)})
    models = {alias:Forecaster(root/registry["models"][model_id]) for alias,model_id in registry["aliases"].items()}
    latest = str(models["jepa"].source.sessions[-1])
    eligible = {}
    for alias,model in models.items():
        all_names = {p["ticker"]:p for p in model.predict_all()}
        one = model.predict_one("WFC")
        for left,right in zip(one["marginal_forecasts"],all_names["WFC"]["marginal_forecasts"]):
            for key in left["raw"]:
                np.testing.assert_allclose(left["raw"][key],right["raw"][key],atol=2e-5,rtol=2e-5)
            for key in left["calibrated"]:
                np.testing.assert_allclose(left["calibrated"][key],right["calibrated"][key],atol=2e-5,rtol=2e-5)
        assert one["conditional_supervised_horizons"]==[20] and not one["nominal_usd_targets_available"]
        assert one["issue_at"]>one["market_close_at"]
        eligible[alias] = sum(p["status"]=="forecast_available" for p in all_names.values())
        save(BUILD/"replays"/(alias+"_WFC_latest.json"),one)
        try:
            model.predict_one("WFC",scenario={"horizon_sessions":5,"standardized_query":[0]*6})
        except ValueError:
            pass
        else:
            raise AssertionError("Untrained 5-session conditional prediction accepted")
        zero = model.predict_one("WFC",scenario={"horizon_sessions":20,"standardized_query":[0]*6})
        assert np.isfinite(zero["conditional_response"]["conditional_mean_log_capital_return"])
    with TestClient(create_app(root/"registry.json")) as client:
        assert client.get("/health").status_code==200
        assert len(client.get("/models").json())==2
        model_id = registry["aliases"]["jepa"]
        assert client.post("/predict-one",json={"ticker":"WFC"}).status_code==400
        response = client.post("/predict-one",json={"model_id":model_id,"ticker":"WFC"})
        assert response.status_code==200 and response.json()["model_id"]==model_id
        rejected = client.post("/predict-one",json={"model_id":model_id,"ticker":"WFC","scenario":{"horizon_sessions":1,"standardized_query":[0]*6}})
        assert rejected.status_code==422
        monitor_response = client.post("/monitor",json={"model_id":model_id,"ticker":"WFC"})
        assert monitor_response.status_code==200,monitor_response.text
        assert monitor_response.json()["monitor_qualification"] is False
        assert monitor_response.json()["confirmed_identity_migration"] is False
        save(BUILD/"replays/WFC_monitor_latest.json",monitor_response.json())
    annual = Forecaster(BUILD/"bundles/annual_2024_market_jepa")
    forecast = annual.predict_one("WFC","2024-06-28")
    receipt = record_issue(BUILD/"verification_receipts",forecast)
    changed = copy.deepcopy(forecast)
    changed["known_reference_price"] *= 1.01
    try:
        record_issue(BUILD/"verification_receipts",changed)
    except ValueError:
        pass
    else:
        raise AssertionError("Issued forecast could be overwritten")
    t = annual.source.issue_index("2024-06-28")
    j = annual.symbols["WFC"]
    y = float(np.log(annual.source.arrays["close"][t+1,j]/annual.source.arrays["close"][t,j]))
    diagnostic = matured_surprise(receipt["path"],str(annual.source.sessions[t+1]),y)
    assert diagnostic["calibration_replaced_after_issue"] is False
    assert 0<=diagnostic["PIT"]<=1
    # Runtime episode rule must equal the exact rule used for qualification.
    with np.load(M6/"calibration/stable_000.npz") as fixture:
        for threshold in (.5,.75,.9,.95,.99,.995):
            a = emitted(fixture["times"],fixture["BOCPD__score"],fixture["BOCPD__allowed"],threshold)
            b = episodes(fixture["times"],fixture["BOCPD__score"],fixture["BOCPD__allowed"],threshold)
            assert a==b
    # Identical fitted functions cannot earn two-window persistence by labels alone.
    rng = np.random.default_rng(171175)
    f = rng.normal(size=(340,3))
    y = (f@np.array([.01,0,0]))[:,None]+rng.normal(0,.01,(340,1))
    monitor = ConditionalBOCPD(prior_from_history(f[:252],y[:252],np.ones((252,1),bool)))
    for i in range(252,280):
        monitor.update(f[i],y[i])
    state = monitor.state_dict()
    same = {key:state for key in ("old","updated","rolling","discounted")}
    confirmation_result = confirmation(same,f[280:],y[280:,0],np.ones(60,bool),draws=512)
    assert confirmation_result["status"]=="insufficient_evidence"
    assert confirmation_result["model_parameters_shared_across_windows"]
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)/"forecast.json"
        subprocess.run([str(PROJECT/".venv/bin/python"),"-I",str(root/"predict.py"),"--model","jepa", "--ticker","WFC","--output",str(output)],
                        cwd=temporary,check=True,timeout=60)
        assert read(output)[0]==models["jepa"].predict_one("WFC")
    save(BUILD/"RELEASE_VERIFICATION.json",{"at":utc(),"eight_model_bundles":replays,
         "latest_session":latest,"eligible_symbols":eligible,"one_all_raw_and_calibrated_parity":True,
         "analytic_lognormal_moments":True,"conditional_horizon_and_support_limits":True,
         "HTTP_explicit_models_and_errors":True,"HTTP_M6_qualification_separate":True,
         "immutable_issued_forecast_and_maturity":True,"identical_function_persistence_negative_control":True,
         "runtime_episode_qualification_parity":True,"isolated_deployment_CLI":True,
         "neural_training_on_request":False,"economic_identity_claim":False})
    print("All eight saved models replayed; standalone CLI, HTTP API and monitor checks passed",flush=True)


if __name__=="__main__":
    main()
