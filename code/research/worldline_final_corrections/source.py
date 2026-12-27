"""Versioned, primary-source-only repair of the admitted VIX term feature."""
from __future__ import annotations
from datetime import datetime,timezone
import shutil
import numpy as np
import pandas as pd
from .common import BASE,BUILD,REVIEW,read,save,sha,utc

DESTINATION=BUILD/"source_primary_vix3m_v2"


def primary(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False)
    frame["DATE"]=pd.to_datetime(frame["DATE"])
    frame=frame[frame.DATE.dt.year!=2021].copy()
    frame["CLOSE"]=pd.to_numeric(frame.CLOSE,errors="raise")
    assert not frame.DATE.duplicated().any()
    return frame.set_index("DATE")["CLOSE"]


def main():
    if (DESTINATION/"QUALIFIED.json").exists():
        return
    registry=read(BASE/"delivery/registry.json")
    bundle=BASE/"delivery"/registry["models"][registry["aliases"]["jepa"]]
    source=bundle/"inputs"
    meta=read(source/"source.json")
    sessions=np.asarray(meta["sessions"])
    assert not any(s.startswith("2021") for s in sessions)
    grid=pd.to_datetime(sessions)
    vix_path,v3_path=BASE/"refresh/VIX_primary.csv",BASE/"refresh/VIX3M_primary.csv"
    vix,v3=primary(vix_path).reindex(grid).to_numpy(float),primary(v3_path).reindex(grid).to_numpy(float)
    old=np.load(source/"context.npy",mmap_mode="r")
    context=np.array(old,copy=True)
    reconstructed=np.exp(old[:,6].astype(float)+old[:,7].astype(float))
    valid=np.isfinite(reconstructed)&np.isfinite(v3)&(v3>0)
    error=np.abs(reconstructed[valid]/v3[valid]-1)
    assert valid.sum()==3903 and (error<=.01).all()
    last_supported=str(sessions[np.flatnonzero(valid)[-1]])
    assert last_supported=="2026-07-17"
    admitted_vix=np.exp(old[:,6].astype(float))
    companion=np.isfinite(admitted_vix)&(admitted_vix>0)&np.isfinite(vix)&(vix>0)
    companion&=np.abs(admitted_vix-vix)<=np.maximum(.05,.01*vix)
    fill=(sessions>last_supported)&~np.isfinite(context[:,7])&companion&np.isfinite(v3)&(v3>0)
    context[fill,7]=(np.log(v3[fill])-old[fill,6].astype(float)).astype(np.float32)
    np.testing.assert_array_equal(context[np.isfinite(old)],old[np.isfinite(old)])
    np.testing.assert_array_equal(context[:,:7],old[:,:7])
    np.testing.assert_array_equal(context[:,8:],old[:,8:])
    assert fill.any()
    parameter_cutoff=read(BASE/"folds/serving/plan.json")["fit"][1]
    assert not fill[sessions<=parameter_cutoff].any()
    np.testing.assert_array_equal(context[sessions<=parameter_cutoff],old[sessions<=parameter_cutoff])
    DESTINATION.mkdir(parents=True,exist_ok=True)
    for name,relative in meta["arrays"].items():
        if name=="context":
            np.save(DESTINATION/relative,context)
        else:
            shutil.copy2(source/relative,DESTINATION/relative)
    definition={"at":utc(),"version":"worldline_source_primary_vix3m_2026-11-17_v2",
         "parent_input_metadata_sha256":sha(source/"source.json"),"old_last_supported":last_supported,
         "restored_dates":sessions[fill],"restored_rows":int(fill.sum()),"historical_overlap":int(valid.sum()),
         "maximum_historical_relative_difference":float(error.max()),"companion_VIX_tolerance":"max(.05,1% of primary)",
         "units":"VIX3M and VIX index levels in volatility points; log term ratio reconstructed using unchanged admitted VIX",
         "primary_sources":{str(p.relative_to(BASE)):sha(p) for p in (vix_path,v3_path)},
         "acquisition_times_utc":{p.name:datetime.fromtimestamp(p.stat().st_mtime,tz=timezone.utc).isoformat() for p in (vix_path,v3_path)},
         "checked_at":utc(),"source_dates_through":str(sessions[-1]),"historical_availability":"modern-vintage daily primary values, same after-close availability approximation",
         "date_text_filtered_before_numeric_conversion":True,"reserved_values_decoded":False,
         "previous_loading_disclosures_preserved":[str(BASE/"RESERVED_YEAR_LOADING_DISCLOSURE.json"),str(REVIEW/"AUDIT_READ_ORDER_CORRECTION.json")],
         "previous_nonmissing_values_overwritten":False,"other_fields_or_prices_changed":False,
         "parameter_cutoff":parameter_cutoff,"parameter_fit_inputs_changed":False,"neural_updates":0}
    save(DESTINATION/"audit.json",definition)
    save(DESTINATION/"manifest.json",{"version":definition["version"],"files":{relative:sha(DESTINATION/relative) for relative in meta["arrays"].values()},
         "audit_sha256":sha(DESTINATION/"audit.json"),"parent_input_metadata_sha256":sha(source/"source.json")})
    meta["parent_source_manifest_sha256"]=meta["source_manifest_sha256"]
    meta["source_manifest_sha256"]=sha(DESTINATION/"manifest.json")
    meta["source_version"]=definition["version"]
    save(DESTINATION/"source.json",meta)
    save(DESTINATION/"QUALIFIED.json",{"at":utc(),"source_manifest_sha256":sha(DESTINATION/"manifest.json"),
         "restored_rows":int(fill.sum()),"fit_inputs_byte_identical":True,"previous_values_preserved":True,
         "predictive_benefit_measured":False,"current_SEC_fields_refreshed":False})
    print({"restored_term_feature_rows":int(fill.sum()),"source_end":str(sessions[-1]),"weights_unchanged":True},flush=True)


if __name__=="__main__":main()
