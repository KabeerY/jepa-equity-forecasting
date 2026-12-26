from pathlib import Path
from worldline_final_build.common import PROJECT,read,save,sha,utc,clean

BASE = PROJECT/"artifacts/research/worldline_final_build_2026-11-17_v1"
BUILD = PROJECT/"artifacts/research/worldline_final_corrected_2026-11-17_v2"
M6 = PROJECT/"artifacts/research/worldline_final_m6_v3_2026-11-17_v1"
V2 = PROJECT/"artifacts/research/worldline_final_m6_v2_2026-11-17_v1"
SOURCE = PROJECT/"artifacts/research/worldline_final_source_2026-11-16_v1"
REVIEW = PROJECT/"docs/research_examples/2026-11-17/final_delivery_review"


def authorize():
    path=BUILD/"authorization.json"
    if path.exists():
        return
    files=[PROJECT/"docs/experiments/E23.md",REVIEW/"README.md",REVIEW/"PROTOCOL.md",
           REVIEW/"independent_audit.json",REVIEW/"forecast_diagnostics.json",REVIEW/"diagnostic_uncertainty.json"]
    save(path,{"at":utc(),"study_scope":"Frozen-weight mean/scale correction, primary-source repair and fixed monitoring checks",
         "architecture_and_neural_weights_frozen":True,"neural_optimizer_updates":0,
         "M6_new_cases":1920,"M6_fixed_suite_once":True,"three_mean_shrinkage_scalars_per_calibrator":True,
         "primary_VIX3M_versioned_repair":True,"paid_resources":False,"agents":False,
         "dashboard_or_academic_work":False,
         "material":{str(p.relative_to(PROJECT)):sha(p) for p in files},
         "original_release_manifest_sha256":sha(BASE/"FINAL_MANIFEST.json")})
