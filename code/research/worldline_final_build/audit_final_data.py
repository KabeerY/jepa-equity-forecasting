"""Audit final on-disk support, chronology and file hashes without altering fits."""
from __future__ import annotations
import numpy as np
from .common import BUILD,SOURCE,read,save,sha,utc


def main():
    results = {}
    for name in ("annual_2024","annual_2025","annual_2026","serving"):
        folder = BUILD/"folds"/name
        plan = read(folder/"plan.json")
        source = BUILD/"refreshed_source" if name=="serving" else SOURCE
        meta = read(source/"manifest.json")
        sessions = np.asarray(meta["sessions"])
        ciks,roles = np.asarray(meta["ciks"]),np.asarray(meta["issuer_split"])
        _,first = np.unique(ciks,return_index=True)
        canonical = np.zeros(len(ciks),bool)
        canonical[first] = True
        normal = read(folder/"normalization.json")
        if name!="serving":
            assert set(normal["fit_ciks"]).issubset(set(ciks[roles=="fit"]))
        unsafe = np.load(source/"unsafe_transition.npy",mmap_mode="r")
        prefix = np.r_[np.zeros((1,len(ciks)),int),np.cumsum(unsafe,axis=0)]
        support = {}
        for fold in ("fit","calibrate","development"):
            path = folder/"data"/fold
            if not path.exists():
                continue
            values = {p.stem:np.load(p,mmap_mode="r") for p in path.glob("*.npy")}
            issue,asset,role = values["issue"],values["asset"],values["role"]
            masks = values["target_mask"]
            assert canonical[asset].all()
            assert not any(str(s).startswith("2021") for s in sessions[issue])
            end = plan.get("calibration_maturity_end",plan[fold][1]) if fold=="calibrate" else plan[fold][1]
            assert (sessions[issue]>=plan[fold][0]).all() and (sessions[issue]<=plan[fold][1]).all()
            for j,h in enumerate((1,5,20)):
                t,a = issue[masks[:,j]],asset[masks[:,j]]
                assert (sessions[t+h]<=end).all()
                assert (prefix[t+h+1,a]-prefix[t+1,a]==0).all()
                assert np.isfinite(values["target"][masks[:,j],j]).all()
            if name!="serving":
                np.testing.assert_array_equal(role,roles[asset])
            support[fold] = {str(r):{"rows":int((role==r).sum()),"dates":len(np.unique(issue[role==r])),
                        "issuers":len(set(ciks[asset[role==r]])),"horizon_counts":masks[role==r].sum(0).tolist(),
                        "risk_count":int(values["risk_mask"][role==r].sum()),"activity_count":int(values["activity_mask"][role==r].sum())}
                        for r in np.unique(role)}
        if name=="serving":
            assert support["calibrate"]["fit"]["dates"]==126
        hashes = {str(p.relative_to(folder)):sha(p) for p in sorted((folder/"data").rglob("*.npy"))}
        result = {"at":utc(),"actual_on_disk_support":support,"array_sha256":hashes,
                  "maturity_universe_corporate_action_checks_passed":True,
                  "preparation_manifest_sha256":sha(folder/"data_manifest.json"),
                  "preparation_support_is_intermediate_for_serving_calibration":name=="serving",
                  "serving_origin_restriction":"126 origins retained after snapshot-maturity construction" if name=="serving" else None,
                  "weights_targets_and_transforms_changed":False}
        save(folder/"ACTUAL_DATA_SUPPORT.json",result)
        results[name] = result
    save(BUILD/"FINAL_DATA_AUDIT.json",results)


if __name__=="__main__":
    main()
