"""Seal the bounded correction, preserve v1, and record the model-stage endpoint."""
from __future__ import annotations
import subprocess
import sys
from .common import BASE,BUILD,M6,PROJECT,REVIEW,read,save,sha,utc


def main():
    assert not (BUILD/"COMPLETE.json").exists()
    for filename in ("RELEASE_VERIFICATION.json","STANDALONE_ENTRYPOINT_VERIFICATION.json",
                     "RECEIPT_AND_IMPORT_ISOLATION.json","FORECAST_RESULTS.json","CALENDAR_UNCERTAINTY.json",
                     "DOCUMENTATION_COMPLETE.json"):
        assert (BUILD/filename).exists(),filename
    assert read(M6/"status.json")["phase"]=="complete"
    for relative,digest in read(M6/"PROTOCOL_FREEZE.json")["code"].items():assert sha(PROJECT/relative)==digest
    for relative,digest in read(BUILD/"HEAD_PROTOCOL.json")["implementation"].items():assert sha(PROJECT/relative)==digest
    assert sha(PROJECT/"code/research/worldline_final_corrections/monitor.py")==read(M6/"RUNTIME_RULE_FREEZE.json")["runtime_module_sha256"]
    old=read(BASE/"FINAL_MANIFEST.json")
    for relative,digest in old["files"].items():assert sha(PROJECT/relative)==digest,relative
    assert sha(BASE/"FINAL_MANIFEST.json")==read(BASE/"COMPLETE.json")["final_manifest_sha256"]
    save(BUILD/"ORIGINAL_ARCHIVE_FINAL_VERIFICATION.json",{"at":utc(),"files":len(old["files"]),"unchanged":True,
         "manifest_sha256":sha(BASE/"FINAL_MANIFEST.json")})
    root=BUILD/"delivery"
    package={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p!=root/"PACKAGE_MANIFEST.json" and "__pycache__" not in p.parts}
    save(root/"PACKAGE_MANIFEST.json",{"at":utc(),"files":package,"models":3,"base_weights_unchanged":True,
         "training_labels_required":False,"M6_qualification":False,"source_and_head_versioned":True})
    subprocess.run([sys.executable,"-I",str(root/"verify.py")],check=True,timeout=120)
    selected=[]
    for folder in (BUILD,M6,PROJECT/"code/research/worldline_final_corrections",REVIEW,
                   PROJECT/"docs/research_examples/2026-11-17/final_delivery_corrections"):
        selected.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                        and p not in (BUILD/"FINAL_MANIFEST.json",BUILD/"COMPLETE.json"))
    selected.extend([PROJECT/"docs/experiments/E23.md",
                     PROJECT/"docs/experiments/E23.md",
                     PROJECT/"docs/DECISION_LOG.md",
                     PROJECT/"docs/experiments/E23.md"])
    files={str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(selected))}
    save(BUILD/"FINAL_MANIFEST.json",{"at":utc(),"files":files,"original_manifest_sha256":sha(BASE/"FINAL_MANIFEST.json"),
         "neural_optimizer_updates":0,"M6_panels":1920,"explicit_serving_models":3,
         "completion_receipt_detached":True,"model_work_closed":True})
    for relative,digest in files.items():assert sha(PROJECT/relative)==digest,relative
    save(BUILD/"COMPLETE.json",{"at":utc(),"status":"final_correction_complete_model_development_closed",
         "final_manifest_sha256":sha(BUILD/"FINAL_MANIFEST.json"),"verified_files":len(files),
         "original_release_files_verified":len(old["files"]),"neural_updates":0,"M6_qualified":False,
         "models":read(root/"registry.json"),"automatic_next_campaign":False})
    print({"complete":True,"sealed_files":len(files),"original_files_unchanged":len(old["files"]),"models":3},flush=True)


if __name__=="__main__":main()
