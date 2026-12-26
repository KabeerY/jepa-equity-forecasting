"""Build the two explicit serving bundles and all six annual replay bundles."""
from __future__ import annotations
import importlib.metadata
from pathlib import Path
import shutil

from .common import BUILD,M6,read,save,sha,utc
from .export import export


def main():
    assert (M6/"RESULTS.json").exists()
    root = BUILD/"delivery"
    root.mkdir(exist_ok=True)
    registry = {"schema":"worldline.registry.v1","models":{},"aliases":{}}
    annual = {}
    for name in ("annual_2024","annual_2025","annual_2026","serving"):
        fold = BUILD/"folds"/name
        assert (fold/"NEURAL_COMPLETE.json").exists() and (fold/"REFERENCE_COMPLETE.json").exists()
        assert (fold/"ASSESSMENT_COMPLETE.json").exists()
        for kind in ("MARKET_JEPA","PCA_RIDGE"):
            destination = root/"models"/(name+"_"+kind.lower()) if name=="serving" else None
            bundle = export(fold,kind,destination=destination)
            meta = read(bundle/"manifest.json")
            if name=="serving":
                registry["models"][meta["model_id"]] = str(bundle.relative_to(root))
                registry["aliases"]["jepa" if kind=="MARKET_JEPA" else "pca"] = meta["model_id"]
            else:
                annual[meta["model_id"]] = str(bundle.relative_to(BUILD))
    save(root/"registry.json",registry)
    save(BUILD/"annual_replay_bundles.json",annual)
    packages = ("numpy","torch","scipy","fastapi","uvicorn","httpx")
    versions = {name:importlib.metadata.version(name) for name in packages}
    (root/"requirements.txt").write_text("\n".join(f"{name}=={version}" for name,version in versions.items())+"\n")
    launcher = '''import sys
sys.dont_write_bytecode=True
import argparse,json
from pathlib import Path
root=Path(__file__).resolve().parent
registry=json.loads((root/"registry.json").read_text())
parser=argparse.ArgumentParser(description="WORLDLINE fixed-weight known-close forecast")
parser.add_argument("--model",required=True,help="jepa, pca, or an explicit ID in registry.json")
parser.add_argument("--ticker",action="append")
parser.add_argument("--all",action="store_true")
parser.add_argument("--as-of")
parser.add_argument("--scenario",help="JSON 20-session standardized driver summary")
parser.add_argument("--monitor",action="store_true")
parser.add_argument("--receipt-dir",type=Path)
parser.add_argument("--output",type=Path)
args=parser.parse_args()
model_id=registry["aliases"].get(args.model,args.model)
if model_id not in registry["models"]: parser.error("Unknown model; inspect registry.json")
if not args.all and not args.ticker: parser.error("Use --ticker SYMBOL or --all")
bundle=root/registry["models"][model_id]
sys.path.insert(0,str(bundle/"app"))
from worldline_final_build.inference import Forecaster
model=Forecaster(bundle)
if args.monitor:
    if args.all or len(args.ticker)!=1: parser.error("Monitor requires exactly one --ticker")
    from worldline_final_build.monitor import ResponseMonitor
    value=ResponseMonitor(model).analyze(args.ticker[0],args.as_of)
else:
    value=model.predict(args.as_of,None if args.all else args.ticker,json.loads(args.scenario) if args.scenario else None)
    if args.receipt_dir:
        from worldline_final_build.ledger import record_issue
        for forecast in value:
            if forecast["status"]=="forecast_available": record_issue(args.receipt_dir,forecast)
text=json.dumps(value,indent=2,allow_nan=False)+"\\n"
if args.output: args.output.write_text(text)
else: print(text,end="")
'''
    (root/"predict.py").write_text(launcher)
    (root/"serve.py").write_text('''import sys
sys.dont_write_bytecode=True
import argparse,json
from pathlib import Path
root=Path(__file__).resolve().parent
r=json.loads((root/"registry.json").read_text())
first=next(iter(r["models"].values()))
sys.path.insert(0,str(root/first/"app"))
from worldline_final_build.service import create_app
app=create_app(root/"registry.json")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8088)
    args=parser.parse_args()
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=args.port)
''')
    (root/"verify.py").write_text('''import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
m=json.loads((root/"PACKAGE_MANIFEST.json").read_text())
for relative,expected in m["files"].items():
    with (root/relative).open("rb") as f: actual=hashlib.file_digest(f,"sha256").hexdigest()
    assert actual==expected,relative
print(f"Verified {len(m['files'])} packaged files")
''')
    save(BUILD/"ASSEMBLED.json",{"at":utc(),"registry":registry,"annual_replay_bundles":annual,
         "serving_models":2,"annual_models":6,"versions":versions,"training_dependencies_in_runtime":False})


if __name__=="__main__":
    main()
