"""Package input-only inference, with paths resolved entirely inside the export."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .common import BUILD, M6, PHASE1, PROJECT, SOURCE, read, save, sha, utc


def vendor(folder):
    app = folder / "app"
    for cache in app.rglob("__pycache__"):
        shutil.rmtree(cache)
    package = app / "worldline_final_build"
    package.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", "inputs.py", "inference.py", "service.py", "ledger.py", "changepoint.py", "monitor.py"):
        shutil.copy2(Path(__file__).parent / name, package / name)
    core = app / "worldline_core"
    core.mkdir(exist_ok=True)
    (core / "__init__.py").write_text('"""Frozen inference-only neural layers."""\n')
    source = (PROJECT / "code/research/worldline_final/model.py").read_text()
    tree = ast.parse(source)
    classes = [ast.get_source_segment(source, n) for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name in ("Encoder", "ForecastModel")]
    (core / "model.py").write_text("from __future__ import annotations\nimport math\nimport numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\n\n"+"\n\n".join(classes)+"\n")
    (folder / "predict.py").write_text(
        'import sys\nsys.dont_write_bytecode=True\nfrom pathlib import Path\n'
        'sys.path.insert(0,str(Path(__file__).resolve().parent/"app"))\n'
        'from worldline_final_build.inference import main\n'
        'if __name__ == "__main__":\n    main()\n')


def scenario_support(fold):
    path = BUILD / "support_cache" / (fold.name + ".json")
    if path.exists():
        return read(path)
    data = fold / "data/fit"
    mask = np.load(data / "condition_mask.npy")[:,2] & np.load(data / "target_mask.npy")[:,2]
    mask &= np.load(data / "role.npy") == "fit"
    u = np.load(data / "condition.npy",mmap_mode="r")[mask,2].astype(float)
    center = u.mean(0)
    covariance = np.cov(u,rowvar=False)
    values,vectors = np.linalg.eigh(covariance)
    inverse = (vectors/np.maximum(values,1e-8)) @ vectors.T
    distances = np.einsum("ni,ij,nj->n",u-center,inverse,u-center)
    result = {"lower":np.quantile(u,.005,axis=0),"upper":np.quantile(u,.995,axis=0),
              "center":center,"inverse_covariance":inverse,"joint_threshold":float(np.quantile(distances,.995)),
              "fit_rows":len(u),"fit_only":True,"definition":"per-axis .005/.995 and joint .995 fit empirical support"}
    save(path,result)
    return read(path)


def export_inputs(folder, source=SOURCE, physical=None):
    from exchange_calendars import get_calendar

    physical = physical or PHASE1 / "physical"
    destination = folder / "inputs"
    destination.mkdir(parents=True,exist_ok=True)
    meta = read(source / "manifest.json")
    dates = np.asarray(meta["sessions"])
    from information_expansion.panel import segments
    segment = np.zeros(len(dates),np.int16)
    for i,part in enumerate(segments(dates)):
        segment[part] = i
    arrays = {}
    for key in ("stock","context","facts","facts_publication_age","facts_period_age","filing_memory",
                "loading_counts","close","log_drivers","unsafe_transition"):
        arrays[key] = key+".npy"
        shutil.copy2(source / arrays[key],destination / arrays[key])
    for key in ("prior","sigma_daily","factor_rms"):
        arrays[key] = key+".npy"
        shutil.copy2(physical / arrays[key],destination / arrays[key])
    calendar = get_calendar("XNYS")
    session_dates = calendar.sessions_in_range(str(dates[0]),str(np.datetime64(str(dates[-1]))+np.timedelta64(100,"D")))
    exchange = [t.strftime("%Y-%m-%d") for t in session_dates]
    closes = {t.strftime("%Y-%m-%d"):calendar.session_close(t).isoformat() for t in session_dates}
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    issues = {date:datetime.fromisoformat(date+"T18:00:00").replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc).isoformat()
              for date in exchange}
    save(destination / "source.json", {"sessions":dates,"segment":segment,"tickers":meta["tickers"],
         "ciks":meta["ciks"],"issuer_split":meta["issuer_split"],"arrays":arrays,
         "exchange_calendar":exchange,"session_close_utc":closes,"session_issue_utc":issues,"source_version":source.name,
         "source_manifest_sha256":sha(source / "manifest.json"),"contains_training_targets":False,
         "numerical_2021_observations":False})


def export(fold, kind, *, destination=None, source=None, legacy=False):
    fold = Path(fold)
    if source is None:
        plan = read(fold / "plan.json") if (fold / "plan.json").exists() else {}
        source = BUILD / "refreshed_source" if plan.get("source_version")=="refreshed_source" else SOURCE
    name = f"{fold.name}_{kind.lower()}"
    folder = Path(destination or BUILD / "bundles" / name)
    folder.mkdir(parents=True,exist_ok=True)
    vendor(folder)
    export_inputs(folder,source,fold / "physical" if not legacy else PHASE1 / "physical")
    for filename in ("normalization.json","target_normalization.json"):
        shutil.copy2(fold / filename,folder / filename)
    calibration_path = fold / "assessment" / kind / "calibration.json"
    if calibration_path.exists():
        shutil.copy2(calibration_path,folder / "calibration.json")
    else:
        save(folder / "calibration.json",{"qualified":False,"scale_multipliers":[1,1,1],
             "last_label_maturity":"9999-12-31","reason":"no qualified recent calibration attached"})
    save(folder / "scenario_support.json",scenario_support(fold))
    if (M6/"query_bank.json").exists():
        shutil.copy2(M6/"query_bank.json",folder/"m6_query_bank.json")
        selection = read(M6/"CALIBRATION_SELECTION.json") if (M6/"CALIBRATION_SELECTION.json").exists() else {}
        qualification = {"threshold":selection.get("thresholds",{}).get("BOCPD",.995),
                         "monitor_qualification":False,"qualification_status":"fixed tests pending"}
        if (M6/"RESULTS.json").exists():
            result = read(M6/"RESULTS.json")
            qualification.update(result["qualification"]["BOCPD"],threshold=result["thresholds"]["BOCPD"],
                                 qualification_status="complete",results_sha256=sha(M6/"RESULTS.json"))
        save(folder/"m6_qualification.json",qualification)
    if kind == "MARKET_JEPA":
        if legacy:
            checkpoint = PHASE1 / "stage_checkpoints/F5/MARKET_JEPA_R_attention_161165_67bc5bbdc8/best_response.pt"
        else:
            checkpoint = fold / "model.pt"
        shutil.copy2(checkpoint,folder / "model.pt")
    elif kind == "PCA_RIDGE":
        shutil.copy2(fold / "reference.npz",folder / "reference.npz")
    else:
        raise ValueError(kind)
    cutoff = "2018-12-31" if legacy else read(fold / "plan.json")["fit"][1]
    files = {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name != "manifest.json" and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    identity = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()[:12]
    save(folder / "manifest.json",{"schema":"worldline.standalone.v1","at":utc(),"model_id":name+"_"+identity,
         "model_kind":kind,"source_version":source.name,"parameter_cutoff":cutoff,
         "files":files,"scope":"current-constituent-conditioned, modern-vintage retrospective capital-price forecasts",
         "conditional_supervised_horizons":[20],"marginal_horizons":[1,5,20],
         "nominal_usd_mapping_qualified":False,"training_labels_required":False,
         "absolute_experiment_paths_required":False,"graph_enabled":False})
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fold",type=Path)
    parser.add_argument("--kind",choices=["MARKET_JEPA","PCA_RIDGE"],default="MARKET_JEPA")
    parser.add_argument("--legacy",action="store_true")
    args = parser.parse_args()
    print(export(args.fold,args.kind,legacy=args.legacy))


if __name__ == "__main__":
    main()
