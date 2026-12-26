"""Meaningful frozen-kernel equivalence, request independence and cutoff checks."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .common import BUILD, PHASE1, PROJECT, read, save, utc
from .export import export
from .inputs import InputSnapshot


def main():
    from worldline_final.common import setup
    from worldline_final.data import Source,Dataset
    from worldline_final.features import raw_batch
    from worldline_final.model import ForecastModel
    import torch

    setup(161165)
    folder = export(PHASE1,"MARKET_JEPA",legacy=True)
    snapshot = InputSnapshot(folder / "inputs",read(folder / "normalization.json"))
    source = Source()
    dates = ["2020-06-30","2023-06-30","2026-08-27"]
    issues = np.array([snapshot.issue_index(d) for d in dates])
    assets = np.array([list(snapshot.names).index(t) for t in ["WFC","MSFT","XOM"]])
    history = snapshot.history(issues,assets,"R",252)
    original = source.history(issues,assets,"R",252)
    for key in original:
        np.testing.assert_array_equal(original[key],history[key],err_msg=key)
    data = Dataset("development","R",252)
    rows = np.array([0,len(data)//2,len(data)-1])
    t,a = data.data["issue"][rows],data.data["asset"][rows]
    np.testing.assert_array_equal(raw_batch(data,rows),snapshot.raw_summary(t,a,snapshot.history(t,a,"R",252)))
    # Load deployment implementation as its own import; it has no experiment imports.
    sys.path.insert(0,str(folder / "app"))
    from .inference import Forecaster
    model = Forecaster(folder)
    old = torch.load(folder / "model.pt",map_location="cpu",weights_only=False)
    frozen = ForecastModel(old["spec"]).eval()
    frozen.load_state_dict(old["state_dict"],strict=True)
    with torch.inference_mode():
        expected = frozen(data.batch(rows,"cpu",with_targets=False))
    actual,_ = model._parameters(int(t[0]),np.array([a[0]]),None)
    for key,value in zip(("weights","location","scale"),actual):
        np.testing.assert_allclose(value[0],expected[key][0].numpy(),rtol=2e-5,atol=2e-7)
    one = model.predict_one("WFC","2024-06-28")
    all_predictions = {p["ticker"]:p for p in model.predict_all("2024-06-28")}
    for left,right in zip(one["marginal_forecasts"],all_predictions["WFC"]["marginal_forecasts"]):
        for key in left["raw"]:
            np.testing.assert_allclose(left["raw"][key],right["raw"][key],atol=2e-5,rtol=2e-5)

    class Censored:
        def __init__(self,array,cutoff):
            self.array,self.cutoff = array,cutoff
            self.shape = array.shape
        def __getitem__(self,index):
            first = index[0] if isinstance(index,tuple) else index
            time_ids = np.arange(self.shape[0])[first]
            assert np.all(time_ids<=self.cutoff), "Serving attempted to read a future observation"
            return self.array[index]

    cutoff = model.source.issue_index("2024-06-28")
    model.source.arrays = {key:Censored(array,cutoff) for key,array in model.source.arrays.items()}
    model.source.prior = model.source.arrays["prior"]
    censored = model.predict_one("WFC","2024-06-28")
    assert censored == one
    try:
        model.predict_one("WFC","2024-06-28",{"horizon_sessions":1,"standardized_query":[0]*6})
    except ValueError as error:
        assert "only_at_20" in str(error)
    else:
        raise AssertionError("Unsupported conditional horizon was accepted")
    try:
        model.predict_one("WFC","2024-06-28",{"horizon_sessions":20,"standardized_query":[100]*6})
    except ValueError as error:
        assert "outside" in str(error)
    else:
        raise AssertionError("Unqualified scenario extrapolation was accepted")
    assert model.predict_one("UNKNOWN","2024-06-28")["status"] == "unsupported"
    assert not one["nominal_usd_targets_available"]
    assert one["issue_at"] > one["market_close_at"]
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)/"prediction.json"
        subprocess.run([str(PROJECT/".venv/bin/python"),"-I",str(folder/"predict.py"),"--bundle",str(folder),
                        "--ticker","WFC","--as-of","2024-06-28","--output",str(output)],
                       cwd=temporary,check=True,timeout=60,env={"PYTHONDONTWRITEBYTECODE":"1","OPENBLAS_NUM_THREADS":"1"})
        offline = read(output)[0]
        assert offline == one
    save(BUILD / "INPUT_INFERENCE_VERIFICATION.json",{"at":utc(),"exact_history_fields":list(history),
         "frozen_raw_summary_exact":True,"frozen_checkpoint_parameter_parity":True,"one_all_parity":True,
         "future_array_reads_forbidden":True,"offline_isolated_cwd_replay":True,"teacher_or_targets_needed":False,
         "conditional_horizon_and_support_rejections":True,"nominal_usd_withheld":True,
         "issue_at":"18:00 America/New_York; actual market close separately recorded"})
    print("Input-only history, forecast, cutoff and isolated CLI checks passed",flush=True)


if __name__ == "__main__":
    main()
