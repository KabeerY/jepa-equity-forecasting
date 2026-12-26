"""Portable corrected release. Base weights are byte-identical to the v1 release."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
from .common import BASE,BUILD,M6,PROJECT,read,save,sha,utc
from .source import DESTINATION


def vendor(folder):
    from worldline_final_build.export import vendor as base_vendor
    base_vendor(folder)
    package=folder/"app/worldline_final_corrections"
    package.mkdir(parents=True,exist_ok=True)
    for name in ("__init__.py","inference.py","changepoint.py","monitor.py"):
        shutil.copy2(Path(__file__).with_name(name),package/name)
    text=(PROJECT/"code/research/worldline_final_build/service.py").read_text()
    (package/"service.py").write_text(text)
    launcher=(folder/"predict.py").read_text().replace("from worldline_final_build.inference import main",
                                                     "from worldline_final_corrections.inference import main")
    (folder/"predict.py").write_text(launcher)


def model_manifest(folder,kind,*,components=None):
    files={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob("*"))
           if p.is_file() and p!=folder/"manifest.json" and "__pycache__" not in p.parts}
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()[:12]
    save(folder/"manifest.json",{"schema":"worldline.corrected.standalone.v2","at":utc(),
         "model_id":folder.name+"_"+identity,"model_kind":kind,
         "source_version":read(DESTINATION/"source.json")["source_version"],"parameter_cutoff":"2026-04-20",
         "files":files,"components":components or [],"conditional_supervised_horizons":[20],
         "scope":"current-constituent-conditioned modern-vintage inspected-development forecaster; no architectural superiority claim",
         "neural_weights_changed":False,"training_labels_required":False})
    return read(folder/"manifest.json")["model_id"]


def monitor_files(folder):
    result=read(M6/"RESULTS.json")
    shutil.copy2(M6/"query_bank.json",folder/"m6_query_bank.json")
    save(folder/"m6_qualification.json",result["qualification"]["BOCPD"]|{
         "threshold":result["thresholds"]["BOCPD"],"version":"worldline_final_m6_v3",
         "results_sha256":sha(M6/"RESULTS.json"),"qualification_status":"complete"})


def base_bundle(kind,destination):
    old_registry=read(BASE/"delivery/registry.json")
    alias="jepa" if kind=="MARKET_JEPA" else "pca"
    original=BASE/"delivery"/old_registry["models"][old_registry["aliases"][alias]]
    destination.mkdir(parents=True,exist_ok=True)
    vendor(destination)
    shutil.copytree(DESTINATION,destination/"inputs",dirs_exist_ok=True)
    for name in ("normalization.json","target_normalization.json","scenario_support.json"):
        shutil.copy2(original/name,destination/name)
    weight="model.pt" if kind=="MARKET_JEPA" else "reference.npz"
    shutil.copy2(original/weight,destination/weight)
    assert sha(original/weight)==sha(destination/weight)
    calibration="JEPA_SOURCE" if kind=="MARKET_JEPA" else "PCA_SOURCE"
    shutil.copy2(BUILD/"calibration/serving"/(calibration+".json"),destination/"calibration.json")
    monitor_files(destination)
    return model_manifest(destination,kind)


def main():
    assert (M6/"RESULTS.json").exists() and (BUILD/"FORECAST_RESULTS.json").exists()
    root=BUILD/"delivery"
    root.mkdir(parents=True,exist_ok=True)
    jepa=root/"models/jepa_source_v2";pca=root/"models/pca_source_v2"
    jid=base_bundle("MARKET_JEPA",jepa);pid=base_bundle("PCA_RIDGE",pca)
    hybrid=root/"models/jepa_pca_mean_v2"
    hybrid.mkdir(parents=True,exist_ok=True)
    vendor(hybrid)
    shutil.copytree(jepa,hybrid/"jepa",dirs_exist_ok=True)
    shutil.copytree(pca,hybrid/"pca",dirs_exist_ok=True)
    shutil.copy2(BUILD/"calibration/serving/HYBRID_SOURCE.json",hybrid/"calibration.json")
    monitor_files(hybrid)
    hid=model_manifest(hybrid,"JEPA_PCA_MEAN_SHRINK",components=[jid,pid])
    save(root/"registry.json",{"schema":"worldline.registry.corrected.v2",
        "models":{jid:str(jepa.relative_to(root)),pid:str(pca.relative_to(root)),hid:str(hybrid.relative_to(root))},
        "aliases":{"jepa":jid,"pca":pid,"hybrid":hid},"silent_model_substitution":False})
    for name in ("predict.py","serve.py"):
        text=(BASE/"delivery"/name).read_text().replace('from worldline_final_build.inference import Forecaster','from worldline_final_corrections.inference import Forecaster')
        text=text.replace('from worldline_final_build.monitor import ResponseMonitor','from worldline_final_corrections.monitor import ResponseMonitor')
        text=text.replace('from worldline_final_build.service import create_app','from worldline_final_corrections.service import create_app')
        text=text.replace('jepa, pca, or','jepa, pca, hybrid, or')
        (root/name).write_text(text)
    for name in ("verify.py","requirements.txt"):
        shutil.copy2(BASE/"delivery"/name,root/name)
    save(BUILD/"ASSEMBLED.json",{"at":utc(),"registry":read(root/"registry.json"),"neural_updates":0,
         "weights_byte_identical_to_v1":True,"three_explicit_models":True})


if __name__=="__main__":main()
