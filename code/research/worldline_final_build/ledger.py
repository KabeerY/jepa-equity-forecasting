"""Immutable issued forecasts and explicitly matured one-session diagnostics."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp,ndtr


def record_issue(directory,forecast):
    if forecast.get("status")!="forecast_available":
        raise ValueError("Only eligible issued forecasts can mature")
    text = json.dumps(forecast,sort_keys=True,separators=(",",":"),allow_nan=False)
    digest = hashlib.sha256(text.encode()).hexdigest()
    key = "_".join((forecast["model_id"],forecast["as_of"],forecast["ticker"]))
    path = Path(directory)/(key+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text()!=text+"\n":
            raise ValueError("An issued forecast is immutable; a new model/source needs a new identity")
    else:
        with path.open("x") as stream:
            stream.write(text+"\n")
    return {"path":str(path),"sha256":digest}


def matured_surprise(receipt,matured_at,observed_log_capital_return):
    receipt = json.loads(Path(receipt).read_text())
    one = next(f for f in receipt["marginal_forecasts"] if f["horizon_sessions"]==1)
    if str(matured_at)[:10] != one["horizon_end"]:
        raise ValueError("Outcome does not mature this immutable one-session forecast")
    y = float(observed_log_capital_return)
    if not np.isfinite(y):
        return {"status":"unsupported","reason":"missing_matured_return"}
    key = "calibrated_distribution" if "calibrated_distribution" in one else "raw_distribution"
    parameters = one[key]
    w,mu,sd = (np.asarray(parameters[name],float) for name in ("weights","location","scale"))
    log_density = float(logsumexp(np.log(w)-np.log(sd)-.5*np.log(2*np.pi)-.5*((y-mu)/sd)**2))
    pit = float(w@ndtr((y-mu)/sd))
    tail = min(1.,2*min(pit,1-pit))
    return {"status":"forecast_surprise" if tail<.02 else "insufficient_evidence",
            "forecast_model_id":receipt["model_id"],"forecast_issue_at":receipt["issue_at"],
            "matured_session":str(matured_at)[:10],"log_density":log_density,"PIT":pit,"two_sided_tail_probability":tail,
            "distribution_used":key,"calibration_replaced_after_issue":False,
            "interpretation":"marginal outcome surprise; no structural or economic-identity conclusion"}
