"""Fixed PCA/ridge refits, recent past-only scale calibration and annual receipts."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .common import BUILD, configure_fold, read, save, sha, utc


def fixed_reference(folder):
    from worldline_final.classical import pca_fit, pca_transform
    from worldline_final.data import Dataset
    from worldline_final.features import raw_cache, targets
    from worldline_final.metrics import chunks
    from worldline_final.readouts import Design

    path = folder / "reference.npz"
    if path.exists():
        return
    data = Dataset("fit","R",252)
    raw = raw_cache(data)
    pca = pca_fit(data,raw,32)
    transformed = pca_transform(pca,raw)
    design = Design(transformed)
    y, masks, weights = targets(data)
    condition = np.asarray(data.data["condition"][:,2])
    result = {"pca_mean":pca["mean"],"pca_components":pca["components"],"penalty":np.array(1.),"rank":np.array(32)}
    for task in range(6):
        ids = np.flatnonzero((data.data["role"] == "fit") & masks[:,task])
        conditional = condition if task == 5 else None
        p = design.width+(6+design.interaction_width*6 if task==5 else 0)
        xx,xy,sx,sy,total = np.zeros((p,p)),np.zeros(p),np.zeros(p),0.,0.
        for rows in chunks(ids,4096):
            x = design.linear(rows,conditional).astype(float)
            w,v = weights[rows,task].astype(float),y[rows,task].astype(float)
            wx = w[:,None]*x
            xx += x.T @ wx
            xy += x.T @ (w*v)
            sx += wx.sum(0)
            sy += float(w@v)
            total += float(w.sum())
        mx,my = sx/total,sy/total
        covariance = xx/total-np.outer(mx,mx)
        eigen,vectors = np.linalg.eigh((covariance+covariance.T)/2)
        coef = vectors @ ((vectors.T@(xy/total-mx*my))/(np.maximum(eigen,0)+1.))
        result[f"coef_{task}"] = coef.astype(np.float32)
        result[f"intercept_{task}"] = np.array(float(my-mx@coef))
    np.savez(path,**result)
    save(folder / "REFERENCE_COMPLETE.json",{"at":utc(),"penalty":1.,"rank":32,
         "reference_sha256":sha(path),"fit_rows":int((data.data["role"]=="fit").sum()),
         "hyperparameters_reselected":False,"fit_only_transforms":True})


def predict_reference(folder,data):
    from worldline_final.features import raw_cache, readout_parameters
    from worldline_final.assessment import auxiliary_from_readout

    r = dict(np.load(folder / "reference.npz",allow_pickle=False))
    raw = raw_cache(data)
    x = np.column_stack((raw[:,:13],(raw[:,13:]-r["pca_mean"])@r["pca_components"])).astype(np.float32)
    pred = np.column_stack([x@r[f"coef_{j}"]+r[f"intercept_{j}"] for j in range(5)])
    u = np.asarray(data.data["condition"][:,2])
    design = np.column_stack((x,u,(x[:,:13,None]*u[:,None,:]).reshape(len(data),-1)))
    pred = np.column_stack((pred,design@r["coef_5"]+r["intercept_5"]))
    return readout_parameters(pred,data),auxiliary_from_readout(pred,data)


def predict_neural(folder,data,device="cpu"):
    import torch
    from worldline_final.model import ForecastModel
    from worldline_final.metrics import chunks

    payload = torch.load(folder / "model.pt",map_location="cpu",weights_only=False)
    model = ForecastModel(payload["spec"]).to(device).eval()
    model.load_state_dict(payload["state_dict"],strict=True)
    result = {k:[] for k in ("weights","location","scale","conditional","risk","activity")}
    normal = data.target_normal
    with torch.inference_mode():
        for rows in chunks(np.arange(len(data)),256):
            batch = data.batch(rows,device)
            out = model(batch,batch["condition"])
            for key in ("weights","location","scale"):
                result[key].append(out[key].cpu().numpy())
            result["conditional"].append(out["conditional_location"][:,2].cpu().numpy())
            result["risk"].append((batch["sigma_daily"].log()+normal["risk"]["center"]+
                                   normal["risk"]["scale"]*out["risk_delta"]).cpu().numpy())
            result["activity"].append((normal["activity"]["center"]+normal["activity"]["scale"]*out["activity"]).cpu().numpy())
    result = {k:np.concatenate(v) for k,v in result.items()}
    return tuple(result[k] for k in ("weights","location","scale")),np.column_stack([result[k] for k in ("conditional","risk","activity")])


def predictions(folder,data,kind,device="cpu"):
    path = folder / "assessment" / kind / (data.fold+"_predictions.npz")
    if path.exists():
        with np.load(path,allow_pickle=False) as stored:
            return tuple(stored[k] for k in ("weights","location","scale")),stored["aux"]
    if kind == "MARKET_JEPA":
        params,aux = predict_neural(folder,data,device)
    elif kind == "PCA_RIDGE":
        params,aux = predict_reference(folder,data)
    else:
        from worldline_final.classical import zero_prediction
        params,aux = zero_prediction(data,arithmetic_zero=kind=="ZERO_ARITHMETIC")
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,weights=params[0],location=params[1],scale=params[2],aux=aux)
    return params,aux


def calibrate(folder,data,kind,params):
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    path = folder / "assessment" / kind / "calibration.json"
    if path.exists():
        return read(path)
    roles = np.asarray(data.data["role"])
    admitted = np.isin(roles,["fit","issuer_validation"])
    date = np.asarray(data.data["date_index"])
    target = np.asarray(data.data["target"])
    mask = np.asarray(data.data["target_mask"])
    parameters = [np.asarray(a,dtype=float) for a in params]
    multipliers,details,maturities = [],[],[]
    for j,horizon in enumerate((1,5,20)):
        ids = np.flatnonzero(admitted & mask[:,j])
        observed_dates,inverse,counts = np.unique(date[ids],return_inverse=True,return_counts=True)
        if len(observed_dates) < 63:
            raise ValueError(f"Insufficient calibration dates for {kind} horizon {horizon}")
        weights = 1/(len(observed_dates)*counts[inverse])
        w,mu,sd = [a[ids,j] for a in parameters]
        y = target[ids,j,None]

        def loss(multiplier):
            scale = sd*multiplier
            density = logsumexp(np.log(w)-np.log(scale)-.5*np.log(2*np.pi)-.5*((y-mu)/scale)**2,axis=-1)
            return float(weights@(-density))

        optimum = minimize_scalar(loss,bounds=(.5,3.),method="bounded",options={"xatol":1e-7})
        candidates = [.5,1.,3.,float(optimum.x)]
        chosen = min(candidates,key=loss)
        multipliers.append(chosen)
        maturity = max(data.source.sessions[np.asarray(data.data["issue"])[ids]+horizon])
        maturities.append(str(maturity))
        details.append({"horizon":horizon,"dates":len(observed_dates),"outcomes":len(ids),
                        "scale":chosen,"boundary":chosen in (.5,3.),"raw_NLL":loss(1.),
                        "calibrated_NLL":loss(chosen),"last_mature_label":str(maturity)})
    result = {"at":utc(),"qualified":True,"scale_multipliers":multipliers,"horizons":details,
              "last_label_maturity":max(maturities),"roles":["fit","issuer_validation"],
              "objective":"equal-date negative log likelihood; means and mixture weights fixed",
              "bounds":[.5,3.],"support_only_no_coverage_guarantee":True,"heldout_roles_used":False}
    save(path,result)
    return result


def assess(folder,device="cpu",reference_only=False):
    from worldline_final.common import setup
    from worldline_final.data import Dataset
    from worldline_final.assessment import score

    setup(161165)
    fixed_reference(folder)
    if reference_only:
        return
    cal = Dataset("calibrate","R",252)
    development = Dataset("development","R",252) if (folder / "data/development").exists() else None
    for kind in ("MARKET_JEPA","PCA_RIDGE","EWMA_ZERO_LOG","ZERO_ARITHMETIC"):
        if (folder / "assessment" / kind / "COMPLETE.json").exists():
            continue
        cp,ca = predictions(folder,cal,kind,device)
        calibration = calibrate(folder,cal,kind,cp)
        if development is not None:
            parameters,aux = predictions(folder,development,kind,device)
            for label,multipliers in (("raw",np.ones(3)),("calibrated",np.asarray(calibration["scale_multipliers"]))):
                adjusted = parameters[:2]+(parameters[2]*multipliers[None,:,None],)
                for role in np.unique(development.data["role"]):
                    report,daily = score(adjusted,aux,development,str(role))
                    path = folder / "assessment" / kind / label / str(role)
                    path.mkdir(parents=True,exist_ok=True)
                    save(path / "scorecard.json",report)
                    np.save(path / "daily_losses.npy",daily)
        save(folder / "assessment" / kind / "COMPLETE.json",{"at":utc(),"evaluated":development is not None,
             "calibration_sha256":sha(folder / "assessment" / kind / "calibration.json")})
    save(folder / "ASSESSMENT_COMPLETE.json",{"at":utc(),"all_models_and_all_roles_preserved":True,
          "new_SUP_refit":False,"evaluation_scope":"development-informed retrospective walk-forward"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--reference-only",action="store_true")
    parser.add_argument("--device",default="cpu")
    args = parser.parse_args()
    folder = BUILD / "folds" / args.name
    configure_fold(folder)
    assess(folder,args.device,args.reference_only)


if __name__ == "__main__":
    main()
