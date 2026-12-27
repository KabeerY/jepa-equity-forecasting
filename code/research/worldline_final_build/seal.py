"""Seal the completed finite delivery after all verification receipts exist."""
from __future__ import annotations
import subprocess
import sys

from .common import BUILD,M6,PROJECT,CONFIG,read,save,sha,utc


def main():
    assert not (BUILD/"COMPLETE.json").exists()
    for filename in ("RELEASE_VERIFICATION.json","M6_RUNTIME_CAUSALITY.json","FINAL_DATA_AUDIT.json",
                     "RESERVED_YEAR_LOADING_DISCLOSURE.json","RESERVED_FILTER_EQUIVALENCE.json",
                     "DOCUMENTATION_COMPLETE.json","ALL_SCORING_JOBS_COMPLETE.json"):
        assert (BUILD/filename).exists(),filename
    assert read(M6/"status.json")["phase"]=="complete"
    for relative,expected in read(M6/"PROTOCOL_FREEZE.json")["code"].items():
        assert sha(PROJECT/relative)==expected
    root = BUILD/"delivery"
    files = {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.name!="PACKAGE_MANIFEST.json" and "__pycache__" not in p.parts}
    save(root/"PACKAGE_MANIFEST.json",{"at":utc(),"files":files,"serving_models":2,
         "contains_training_targets":False,"standalone_paths":True,"monitor_qualification":False,
         "provenance_deviations_disclosed":True})
    subprocess.run([sys.executable,"-I",str(root/"verify.py")],check=True,timeout=120)
    selected = []
    for folder in (BUILD,M6,PROJECT/"code/research/worldline_final_build"):
        selected.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                        and p.name not in ("FINAL_MANIFEST.json","COMPLETE.json"))
    selected += [CONFIG,PROJECT/"code/research/worldline_final/progress.py",PROJECT/"docs/experiments/E22.md",
                 PROJECT/"docs/experiments/E22.md",PROJECT/"docs/DECISION_LOG.md",
                 PROJECT/"docs/DECISION_LOG.md",
                 PROJECT/"docs/research_examples/2026-11-17/final_build/README.md"]
    files = {str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(selected))}
    save(BUILD/"FINAL_MANIFEST.json",{"at":utc(),"files":files,"neural_fits":4,"reference_fits":4,
         "annual_pairs":3,"serving_pairs":1,"M6_cases":1920,"M6_promotion":False,
         "no_automatic_further_training":True,"source_loading_deviation":"RESERVED_YEAR_LOADING_DISCLOSURE.json",
         "completion_receipt_is_detached_and_hashes_this_manifest":True})
    # Verify the final archive before issuing the detached completion receipt.
    for relative,expected in files.items():
        assert sha(PROJECT/relative)==expected,relative
    save(BUILD/"COMPLETE.json",{"at":utc(),"status":"model_stage_complete_with_disclosed_limits",
         "final_manifest_sha256":sha(BUILD/"FINAL_MANIFEST.json"),"verified_files":len(files),
         "serving_package":"delivery","M6_qualified":False,"economic_identity_validated":False,
         "raw_reserved_year_never_loaded_claim":False,"reserved_year_training_or_evaluation_use":False,
         "evaluation_scope":"annual backtests and standalone inference"})
    print({"complete":True,"verified_files":len(files),"serving_models":2,"annual_replay_models":6},flush=True)


if __name__=="__main__":
    main()
