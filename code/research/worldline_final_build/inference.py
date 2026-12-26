"""Standalone known-close forecasts; no training-data or target imports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .inputs import InputSnapshot


def read(path):
    return json.loads(Path(path).read_text())


def summaries(weights, location, scale):
    """Exact mixture moments and CDF inversion in float64 log-return units."""
    from math import erf
    w, mu, sd = [np.asarray(x, dtype=np.float64) for x in (weights, location, scale)]
    if not (np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(sd).all()
            and (sd > 0).all() and (w >= 0).all() and np.allclose(w.sum(-1), 1, atol=2e-5)):
        raise ValueError("invalid_distribution_parameters")
    erf_array = np.vectorize(erf, otypes=[float])

    def cdf(value):
        return (w * (.5 + .5 * erf_array((value[..., None]-mu)/(sd*math.sqrt(2))))).sum(-1)

    quantiles = []
    for probability in (.1, .5, .9):
        lo, hi = (mu-12*sd).min(-1), (mu+12*sd).max(-1)
        for _ in range(70):
            middle = (lo+hi)/2
            below = cdf(middle) < probability
            lo, hi = np.where(below, middle, lo), np.where(below, hi, middle)
        quantiles.append(np.expm1((lo+hi)/2))
    exponent = mu+.5*sd**2
    maximum = exponent.max(-1, keepdims=True)
    mean_capital = np.exp(maximum[..., 0]) * (w*np.exp(exponent-maximum)).sum(-1)-1
    return {"mean_log_return": (w*mu).sum(-1), "mean_capital_return": mean_capital,
            "probability_up": 1-cdf(np.zeros(mu.shape[:-1])),
            "capital_return_p10": quantiles[0], "capital_return_p50": quantiles[1],
            "capital_return_p90": quantiles[2]}


class Forecaster:
    def __init__(self, bundle, device="cpu", verify=True):
        self.folder = Path(bundle).resolve()
        self.meta = read(self.folder / "manifest.json")
        if verify:
            for relative, expected in self.meta["files"].items():
                path = (self.folder / relative).resolve()
                if not path.is_relative_to(self.folder):
                    raise ValueError("bundle_path_escape")
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError("bundle_integrity_failure: " + relative)
        torch.set_num_threads(1)
        torch.backends.mha.set_fastpath_enabled(False)
        self.device = device
        self.normal = read(self.folder / "normalization.json")
        self.target_normal = read(self.folder / "target_normalization.json")
        self.calibration = read(self.folder / "calibration.json")
        self.support = read(self.folder / "scenario_support.json")
        self.source = InputSnapshot(self.folder / "inputs", self.normal)
        self.symbols = {str(t): j for j, t in enumerate(self.source.names)}
        self.kind = self.meta["model_kind"]
        if self.kind == "MARKET_JEPA":
            from worldline_core.model import ForecastModel
            payload = torch.load(self.folder / "model.pt", map_location="cpu", weights_only=False)
            self.model = ForecastModel(payload["spec"]).to(device).eval()
            self.model.load_state_dict(payload["state_dict"], strict=True)
        elif self.kind == "PCA_RIDGE":
            self.reference = dict(np.load(self.folder / "reference.npz", allow_pickle=False))
        else:
            raise ValueError("unknown_explicit_model_kind")

    def query(self, scenario):
        if scenario is None:
            return None
        if scenario.get("horizon_sessions") != 20:
            raise ValueError("conditional_head_supervised_only_at_20_sessions")
        value = np.asarray(scenario.get("standardized_query"), float)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError("scenario_requires_six_finite_standardized_coordinates")
        lower, upper = np.asarray(self.support["lower"]), np.asarray(self.support["upper"])
        delta = value-np.asarray(self.support["center"])
        distance = float(delta @ np.asarray(self.support["inverse_covariance"]) @ delta)
        if ((value < lower) | (value > upper)).any() or distance > self.support["joint_threshold"]:
            raise ValueError("scenario_outside_frozen_fit_support")
        return value.astype(np.float32)

    @torch.inference_mode()
    def _parameters(self, t, assets, query):
        s = self.source
        issues = np.full(len(assets), t)
        history = s.history(issues, assets, "R", 252)
        prior = np.asarray(s.prior[t, assets])
        sigma = np.maximum(s.arrays["sigma_daily"][t, assets], .0001)
        beta = np.nan_to_num(prior[:, 2:5], nan=0)
        factor = np.broadcast_to(s.arrays["factor_rms"][t], (len(assets), 3)).copy()
        if self.kind == "MARKET_JEPA":
            batch = {"history": {k: torch.tensor(v, device=self.device) for k,v in history.items()},
                     "prior": torch.tensor(s.normalize(prior, "prior"), device=self.device),
                     "prior_mask": torch.tensor(np.isfinite(prior), device=self.device),
                     "sigma_daily": torch.tensor(sigma, device=self.device),
                     "beta": torch.tensor(beta, device=self.device),
                     "factor_rms": torch.tensor(factor, device=self.device)}
            condition = None
            if query is not None:
                value = np.zeros((len(assets), 3, 6), np.float32)
                value[:, 2] = query
                condition = torch.tensor(value, device=self.device)
            prediction = self.model(batch, condition)
            parameters = [prediction[k].cpu().numpy() for k in ("weights", "location", "scale")]
            conditional = prediction["conditional_location"][:, 2].cpu().numpy() if query is not None else None
        else:
            raw = s.raw_summary(issues, assets, history)
            r = self.reference
            x = np.column_stack((raw[:, :13], (raw[:, 13:]-r["pca_mean"]) @ r["pca_components"])).astype(np.float32)
            pred = np.column_stack([x @ r[f"coef_{j}"]+r[f"intercept_{j}"] for j in range(5)])
            mean = pred[:, :3]*sigma[:, None]*np.sqrt([1,5,20])
            delta = self.target_normal["risk"]["center"] + self.target_normal["risk"]["scale"]*pred[:,3]
            scale = sigma[:,None]*np.sqrt([1,5,20])*np.exp(np.clip(delta,-5,5))[:,None]
            parameters = [np.ones((*mean.shape,1),np.float32), np.clip(mean,-3,3)[...,None].astype(np.float32),
                          np.clip(scale,1e-5,3)[...,None].astype(np.float32)]
            conditional = None
            if query is not None:
                u = np.broadcast_to(query,(len(assets),6))
                design = np.column_stack((x,u,(x[:,:13,None]*u[:,None,:]).reshape(len(assets),-1)))
                correction = design @ r["coef_5"]+r["intercept_5"]
                conditional = (beta*factor*u[:,:3]*np.sqrt(20)).sum(-1)+correction*sigma*np.sqrt(20)
        return parameters, conditional

    def predict(self, as_of=None, tickers=None, scenario=None, batch_size=64):
        s = self.source
        as_of = str(as_of or s.sessions[-1])[:10]
        t = s.issue_index(as_of)
        if as_of < self.meta["parameter_cutoff"]:
            raise ValueError("model_parameters_unavailable_at_requested_issue")
        query = self.query(scenario)
        requested = list(s.names) if tickers is None else list(tickers)
        output, eligible = {}, []
        for ticker in requested:
            j = self.symbols.get(ticker)
            reason = "unknown_symbol" if j is None else s.eligibility(t,j)[1]
            if reason is not None:
                output[ticker] = {"ticker": ticker, "as_of": as_of, "status": "unsupported", "reason": reason,
                                  "model_id": self.meta["model_id"], "source_version": self.meta["source_version"]}
            else:
                eligible.append(j)
        factors = np.asarray(self.calibration.get("scale_multipliers", [1,1,1]), float)
        calibration_available = self.calibration.get("qualified",False) and as_of >= self.calibration["last_label_maturity"]
        for start in range(0,len(eligible),batch_size):
            assets = np.asarray(eligible[start:start+batch_size])
            (w,mu,sd), conditional = self._parameters(t,assets,query)
            raw = summaries(w,mu,sd)
            calibrated = summaries(w,mu,sd*factors[None,:,None]) if calibration_available else None
            for i,j in enumerate(assets):
                ticker = str(s.names[j])
                forecasts = []
                for h_index,horizon in enumerate((1,5,20)):
                    item = {"horizon_sessions": horizon, "horizon_end": s.horizon_end(as_of,horizon),
                            "raw": {k:float(v[i,h_index]) for k,v in raw.items()},
                            "raw_distribution": {"weights":w[i,h_index].tolist(), "location":mu[i,h_index].tolist(),
                                                 "scale":sd[i,h_index].tolist()},
                            "calibration_status": "qualified_recent_past_only" if calibration_available else "unavailable_at_issue"}
                    if calibrated is not None:
                        item["calibrated"] = {k:float(v[i,h_index]) for k,v in calibrated.items()}
                        item["calibrated_distribution"] = {"weights":w[i,h_index].tolist(),"location":mu[i,h_index].tolist(),
                                                            "scale":(sd[i,h_index]*factors[h_index]).tolist()}
                    forecasts.append(item)
                facts_age = np.asarray(s.arrays["facts_publication_age"][t,j,:8])
                record = {"ticker":ticker,"cik":str(s.ciks[j]),"as_of":as_of,
                          "issue_at":s.meta["session_issue_utc"][as_of],
                          "market_close_at":s.meta["session_close_utc"][as_of],"status":"forecast_available",
                          "model_id":self.meta["model_id"],"model_kind":self.kind,
                          "source_version":self.meta["source_version"],"source_snapshot_end":str(s.sessions[-1]),
                          "unit":"comparable_capital_return","known_reference_price":float(s.arrays["close"][t,j]),
                          "reference_price_unit":"vendor_comparable_capital_price; nominal USD mapping unverified",
                          "nominal_usd_targets_available":False,"marginal_forecasts":forecasts,
                          "conditional_supervised_horizons":[20],"joint_paths_available":False,
                          "eligible":True,"publication_age_days":facts_age.tolist(),
                          "original_issuer_role":str(s.roles[j]),"source_scope":self.meta["scope"]}
                if conditional is not None:
                    record["conditional_response"] = {"horizon_sessions":20,"standardized_query":query.tolist(),
                       "conditional_mean_log_capital_return":float(conditional[i]),
                       "interpretation":"response to user-provided driver summary; no scenario probability or joint path"}
                output[ticker] = record
        return [output[t] for t in requested]

    def predict_one(self,ticker,as_of=None,scenario=None):
        return self.predict(as_of,[ticker],scenario)[0]

    def predict_all(self,as_of=None,scenario=None):
        return self.predict(as_of,None,scenario)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--as-of")
    parser.add_argument("--ticker",action="append")
    parser.add_argument("--scenario",help="JSON object, 20-session query only")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    value = Forecaster(args.bundle).predict(args.as_of,args.ticker,json.loads(args.scenario) if args.scenario else None)
    result = json.dumps(value,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
