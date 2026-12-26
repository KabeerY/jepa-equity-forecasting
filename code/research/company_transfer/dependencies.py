"""Locate affected historical measurements; never rewrite or retrain old studies."""

from __future__ import annotations

import numpy as np

from information_expansion.dataset import TARGETS, View

from .common import BASE, PROJECT, SOURCE, STUDENT, read, save, sha, utc
from .source import RepairedView


def any_between(changed, start, stop):
    prefix = np.r_[0, np.cumsum(np.asarray(changed, int))]
    return prefix[np.asarray(stop, int)] > prefix[np.asarray(start, int)]


def audit():
    old, new = View("broad"), RepairedView()
    old.normalization = new.normalization = read(BASE / "broad/normalization.json")
    asset = old.meta["tickers"].index("MNST")
    masks = {}
    for key in ("stock", "close", "comparable_volume", "loading_counts"):
        a, b = old.arrays[key][:, asset], new.arrays[key][:, asset]
        equal = np.isclose(a, b, rtol=0, atol=0, equal_nan=True)
        masks[key] = ~(equal.all(-1) if equal.ndim == 2 else equal)
    broad, source_files = {}, []
    for fold in old.folds:
        path = BASE / "broad" / f"{fold}_samples.npz"
        source_files.append(path)
        with np.load(path) as data:
            ids = np.flatnonzero(data["asset"] == asset)
            issues = data["issue"][ids]
            input_changed = any_between(masks["stock"], issues - 126, issues)
            target_rows, target_fields, daily_rows, risk_rows = [], [], [], []
            for row, issue in zip(ids, issues, strict=True):
                if not (any_between(masks["stock"], issue + 1, issue + 21) or masks["close"][issue] or any_between(masks["close"], issue + 1, issue + 21) or any_between(masks["comparable_volume"], issue - 20, issue + 21)):
                    continue
                target = new.targets(int(issue))
                equal = np.isclose(data["targets"][row], target["values"][asset], rtol=2e-6, atol=1e-7, equal_nan=True)
                if not equal.all():
                    target_rows.append(int(row))
                    target_fields.extend(np.flatnonzero(~equal).tolist())
                if not np.allclose(data["future_returns"][row], target["future_returns"][asset], rtol=1e-6, atol=1e-7, equal_nan=True):
                    daily_rows.append(int(row))
                if not np.isclose(data["risk"][row], new.risk(int(issue))[asset], rtol=2e-6, atol=1e-7, equal_nan=True):
                    risk_rows.append(int(row))
            broad[fold] = {
                "total_rows": len(data["issue"]), "MNST_rows": len(ids),
                "history_dependency_rows": ids[input_changed].tolist(),
                "changed_observable_target_rows": target_rows,
                "changed_observable_target_fields": sorted({TARGETS[k] for k in target_fields}),
                "changed_daily_target_rows": daily_rows, "changed_issue_risk_rows": risk_rows,
                "history_dependency_dates": old.sessions[issues[input_changed]].tolist(),
                "changed_target_dates": old.sessions[data["issue"][target_rows]].tolist(),
            }
    teacher = {}
    troot = PROJECT / "artifacts/research/response_function_qualification_2026-11-15_v2/data"
    for path in sorted(troot.glob("financial_*.npz")):
        if path.name == "financial_reference.npz":
            continue  # reference prior has no company episode indices
        with np.load(path) as data:
            if not {"issue", "asset", "y"} <= set(data.files):
                continue
            selected = np.flatnonzero(data["asset"] == asset)
            issues = data["issue"][selected]
            length = data["y"].shape[1]
            input_rows = selected[any_between(masks["stock"], issues - 126, issues)]
            target_rows = selected[any_between(masks["stock"], issues + 1, issues + length + 1) | any_between(masks["comparable_volume"], issues - 20, issues + length + 1)]
            teacher[path.name] = {"rows": len(data["issue"]), "MNST_rows": len(selected), "input_dependency_rows": input_rows.tolist(), "target_dependency_rows": target_rows.tolist()}
        source_files.append(path)
    student = {}
    for fold in ("fit", "select", "calibrate", "development"):
        folder = STUDENT / "data" / fold
        issue = np.load(folder / "issue.npy")
        assets = np.load(folder / "asset.npy")
        ids = np.flatnonzero(assets == asset)
        times = issue[ids]
        student[fold] = {
            "history_dependency_rows": ids[any_between(masks["stock"], times - 126, times)].tolist(),
            "response_60_dependency_rows": ids[any_between(masks["stock"], times + 1, times + 61) | any_between(masks["comparable_volume"], times - 20, times + 61)].tolist(),
            "last_issue": str(old.sessions[issue.max()]),
        }
    assert all(not broad[f]["history_dependency_rows"] and not broad[f]["changed_observable_target_rows"] for f in ("fit", "select", "calibrate"))
    assert all(not v["history_dependency_rows"] for v in student.values())
    save(SOURCE / "dependency_audit.json", {
        "created_at": utc(), "quote_patch_start": old.sessions[np.flatnonzero(masks["close"])[0]],
        "broad_samples": broad, "function_teacher_v2_and_v3_shared_packets": teacher, "student_v1": student,
        "study_consequences": {
            "information_expansion_broad": "development inputs/targets listed; old later scores require versioned replay before reuse",
            "behavior_completion_broad": "same broad sample dependencies; fit/selection/calibration weights unchanged, later affected measurements need versioned replay",
            "response_student": "five response episodes already corrected; all inputs and 1/5/20-session outcomes unchanged",
            "response_function_v2_v3": "consult exact packet rows above; unaffected numerical episodes are not invalidated",
            "response_persistence_original_32_and_company_response_v3_1": "qualified original historical cohort ends before 2026; no dependence on the patched broad MNST rows",
            "stock_pilot_and_market_review_2018": "historical source ends before quote patch; unaffected",
            "old_modern_feature_store_M1_M2": "not a substitute for the admitted source; no new validation inferred, raw-cache dependencies remain disclosed",
        },
        "source_files": {str(p.relative_to(PROJECT)): sha(p) for p in source_files},
        "new_optimizer_updates": 0, "old_artifacts_changed": False, "2021_numeric_read": False,
        "scope": "window/measurement dependency audit, not a full rescore or validation of old source semantics",
    })
    print({"dependency_audit": "complete", "broad_affected": {k: {"history": len(v["history_dependency_rows"]), "observable_targets": len(v["changed_observable_target_rows"]), "daily_targets": len(v["changed_daily_target_rows"])} for k, v in broad.items()}, "teacher_affected": {k: len(v["target_dependency_rows"]) for k, v in teacher.items()}, "student_60": {k: len(v["response_60_dependency_rows"]) for k, v in student.items()}}, flush=True)


if __name__ == "__main__":
    audit()
