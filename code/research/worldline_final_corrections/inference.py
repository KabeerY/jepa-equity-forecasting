"""Explicit frozen base models and a JEPA-shape/PCA-mean shrinkage model."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from worldline_final_build.inference import Forecaster as BaseForecaster


class Forecaster:
    def __init__(self,bundle,device="cpu",verify=True):
        self.folder=Path(bundle).resolve()
        self.meta=json.loads((self.folder/"manifest.json").read_text())
        if verify:
            for relative,digest in self.meta["files"].items():
                path=(self.folder/relative).resolve()
                if not path.is_relative_to(self.folder):raise ValueError("bundle_path_escape")
                with path.open("rb") as stream:actual=hashlib.file_digest(stream,"sha256").hexdigest()
                if actual!=digest:raise ValueError("bundle_integrity_failure: "+relative)
        self.kind=self.meta["model_kind"]
        self.hybrid=self.kind=="JEPA_PCA_MEAN_SHRINK"
        self.base=BaseForecaster(self.folder/"jepa" if self.hybrid else self.folder,device=device,verify=False)
        self.pca=BaseForecaster(self.folder/"pca",device=device,verify=False) if self.hybrid else None
        self.source=self.base.source
        self.symbols=self.base.symbols
        self.normal=self.base.normal
        self.target_normal=self.base.target_normal
        self.support=self.base.support
        self.calibration=json.loads((self.folder/"calibration.json").read_text())
        if self.hybrid:
            self.alpha=np.asarray(self.calibration["alpha"],float)
            if self.alpha.shape!=(3,) or not np.isfinite(self.alpha).all() or not ((0<=self.alpha)&(self.alpha<=1)).all():
                raise ValueError("invalid_frozen_mean_wrapper")

    def query(self,scenario):return self.base.query(scenario)

    def _parameters(self,t,assets,query):
        params,conditional=self.base._parameters(t,assets,query)
        if not self.hybrid:return params,conditional
        pca,_=self.pca._parameters(t,assets,None)
        w,mu,sd=[np.asarray(v,float) for v in params]
        jmean=(w*mu).sum(-1)
        pmean=(np.asarray(pca[0])*np.asarray(pca[1])).sum(-1)
        center=pmean+self.alpha[None]*(jmean-pmean)
        return (w,mu-jmean[...,None]+center[...,None],sd),conditional

    def predict(self,as_of=None,tickers=None,scenario=None,batch_size=64):
        as_of=str(as_of or self.source.sessions[-1])[:10]
        if self.hybrid and as_of<self.calibration["last_label_maturity"]:
            raise ValueError("fitted_mean_wrapper_unavailable_at_issue; choose an explicit base model for its raw forecast")
        records=BaseForecaster.predict(self,as_of,tickers,scenario,batch_size)
        for record in records:
            record["model_kind"]=self.kind
            record["model_components"]=self.meta.get("components",[self.meta["model_id"]])
            if self.hybrid and record["status"]=="forecast_available":
                record["mean_shrinkage_alpha"]=self.alpha.tolist()
                record["raw_interpretation"]="past-calibration mean wrapper before scale calibration; explicit JEPA and PCA contribution"
                record["mean_fit_available_at"]=self.calibration["last_label_maturity"]
                record["conditional_marginal_coherence"]="not enforced; conditional head remains the same-source original JEPA head"
        return records

    def predict_one(self,ticker,as_of=None,scenario=None):return self.predict(as_of,[ticker],scenario)[0]
    def predict_all(self,as_of=None,scenario=None):return self.predict(as_of,None,scenario)


def main():
    import argparse
    parser=argparse.ArgumentParser(description="Explicit frozen-weight corrected forecast")
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--as-of")
    parser.add_argument("--ticker",action="append")
    parser.add_argument("--scenario")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    value=Forecaster(args.bundle).predict(args.as_of,args.ticker,json.loads(args.scenario) if args.scenario else None)
    text=json.dumps(value,indent=2,allow_nan=False)+"\n"
    if args.output:args.output.write_text(text)
    else:print(text,end="")


if __name__=="__main__":main()
