"""Finite final refits. Frozen numerical kernels, new chronological fit support."""
from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import shutil
import signal
import time

import numpy as np

from .common import BUILD, CONFIG, PHASE1, SOURCE, configure_fold, read, save, sha, utc

STOP = False


def stop(*_):
    global STOP
    STOP = True


def fold_plan(name):
    if name.startswith("annual_"):
        year = int(name.split("_")[-1])
        assert year in (2024, 2025, 2026)
        return {"name": name, "fit": ["2010-01-01", f"{year-1}-06-30"],
                "calibrate": [f"{year-1}-07-01", f"{year-1}-12-31"],
                "development": [f"{year}-01-01", f"{year}-12-31"],
                "all_issuers_fit": False}
    if name == "serving":
        meta = read(SOURCE / "manifest.json")
        dates = np.asarray(meta["sessions"])
        # The last calibration origin's full 20-session packet has matured.
        cal_end = len(dates) - 21
        cal_start = cal_end - 125
        return {"name": name, "fit": ["2010-01-01", str(dates[cal_start-1])],
                "calibrate": [str(dates[cal_start]), str(dates[cal_end])],
                "calibration_maturity_end": str(dates[-1]),
                "all_issuers_fit": True, "source_end": str(dates[-1])}
    raise ValueError(name)


def prepare(folder, plan):
    """Fit transforms on canonical fit issuers; preserve independent maturity masks."""
    from information_expansion.dataset import robust
    from worldline_final import data as d

    folder = Path(folder)
    if (folder / "data_manifest.json").exists():
        return
    cfg = read(PHASE1 / "configuration.json") if (PHASE1 / "configuration.json").exists() else read(
        CONFIG.parents[0] / "worldline_final_2026-11-16_v1.json")
    cfg.update(read(CONFIG))
    cfg.update(fit=plan["fit"], calibration=plan["calibrate"], version=folder.name)
    save(folder / "configuration.json", cfg)
    save(folder / "plan.json", plan)
    physical = folder / "physical"
    physical.mkdir(parents=True, exist_ok=True)
    # These sealed arrays are strictly causal and contain no fitted transforms.
    for old in (PHASE1 / "physical").glob("*.npy"):
        target = physical / old.name
        if not target.exists():
            shutil.copy2(old, target)
    source = d.Source()
    original_roles = source.roles.copy()
    if plan["all_issuers_fit"]:
        source.roles = np.full_like(source.roles, "fit")
    dates = (source.sessions >= plan["fit"][0]) & (source.sessions <= plan["fit"][1])
    names = source.canonical & (source.roles == "fit")
    quoted = np.isfinite(source.arrays["close"][dates][:, names])
    prior = np.load(physical / "prior.npy", mmap_mode="r")
    normal = {}
    for key, values in (("stock", source.arrays["stock"]), ("facts", source.arrays["facts"]), ("prior", prior)):
        normal[key] = robust(np.where(quoted[..., None], values[dates][:, names], np.nan))
    normal["context"] = robust(np.asarray(source.arrays["context"][dates]))
    normal.update(fit_end=plan["fit"][1], fit_ciks=sorted(set(source.ciks[names])),
                  reserved_2021_numeric_read=False, market_rows_weighted_once_per_date=True,
                  prior_names=d.PRIOR_NAMES)
    save(folder / "normalization.json", normal)
    source.normal = normal
    (folder / "normalized").mkdir(exist_ok=True)
    for key, values in (("stock", source.arrays["stock"]), ("context", source.arrays["context"]),
                        ("facts", source.arrays["facts"]), ("prior", prior)):
        np.save(folder / "normalized" / (key + ".npy"), source.normalize(np.asarray(values), key))
    d.FOLDS.clear()
    d.FOLDS.update({key: plan[key] for key in ("fit", "calibrate", "development") if key in plan})
    support = {key: d.prepare_fold(source, key) for key in d.FOLDS}
    # Serving's calibration origins mature against the snapshot, not their last
    # origin. Rebuild it with the later maturity cutoff, then restrict origins.
    if plan.get("calibration_maturity_end"):
        d.FOLDS["calibrate"] = (plan["calibrate"][0], plan["calibration_maturity_end"])
        d.prepare_fold(source, "calibrate")
        cf = folder / "data/calibrate"
        issue = np.load(cf / "issue.npy")
        keep = source.sessions[issue] <= plan["calibrate"][1]
        for path in cf.glob("*.npy"):
            values = np.load(path)
            np.save(path, values[keep])
        save(cf / "origin_restriction.json", {"last_origin": plan["calibrate"][1],
             "maturity_end": plan["calibration_maturity_end"], "origins": len(np.unique(issue[keep])),
             "rows": int(keep.sum())})
    d.fit_targets()
    target_normal = read(folder / "target_normalization.json")
    target_normal["fit_end"] = plan["fit"][1]
    save(folder / "target_normalization.json", target_normal)
    # Audit support, target maturity, issuer roles and the protected-year gap.
    for key in d.FOLDS:
        ff = folder / "data" / key
        issue = np.load(ff / "issue.npy")
        asset = np.load(ff / "asset.npy")
        masks = np.load(ff / "target_mask.npy")
        assert not any(str(x).startswith("2021") for x in source.sessions[issue])
        assert source.canonical[asset].all()
        cutoff = plan.get("calibration_maturity_end", plan[key][1]) if key == "calibrate" else plan[key][1]
        for j, h in enumerate((1, 5, 20)):
            t = issue[masks[:, j]]
            assert (source.sessions[t+h] <= cutoff).all()
            assert (source.segment[t+h] == source.segment[t]).all()
    save(folder / "data_manifest.json", {"at": utc(), "plan": plan, "support": support,
         "source_manifest_sha256": sha(SOURCE / "manifest.json"),
         "physical_reuse": {p.name: sha(p) for p in sorted(physical.glob("*.npy"))},
         "normalization_sha256": sha(folder / "normalization.json"),
         "target_normalization_sha256": sha(folder / "target_normalization.json"),
         "original_roles": original_roles.tolist(), "protected_numeric_year_read": False,
         "maturity_checks_passed": True, "holdouts_fit": plan["all_issuers_fit"],
         "evaluation_label": "development-informed retrospective walk-forward"})


def calibrate_gradient(data, ids, device, folder):
    import torch
    from worldline_final.common import setup
    from worldline_final.training import make_model, model_spec, optimizer_for, step

    path = folder / "gradient_calibration.json"
    if path.exists():
        return read(path)["coefficient"]
    setup(161160)
    model = make_model(model_spec(), device)
    optimizer = optimizer_for(model)
    rng = np.random.default_rng(161160)
    warm = [rng.choice(ids, 256, replace=False) for _ in range(100)]
    batches = [rng.choice(ids, 256, replace=False) for _ in range(100)]
    for i, rows in enumerate(warm):
        step(model, optimizer, data, rows, "SUP", 0, i, device)
        if (i+1) % 25 == 0:
            save(folder / "status.json", {"stage": "disposable_gradient_warmup", "done": i+1, "total": 100, "at": utc()})
    params = tuple(model.encoder.parameters())
    observed, auxiliary = [], []
    for i, rows in enumerate(batches):
        batch, future = data.batch(rows, device), data.future(rows, device)
        _, stats = model.loss(batch, future, "MARKET_JEPA", 1)
        go = torch.autograd.grad(stats["observable"], params, retain_graph=True)
        ga = torch.autograd.grad(stats["auxiliary"], params, allow_unused=True)
        observed.append(float(torch.stack([g.square().sum() for g in go]).sum().sqrt().detach().cpu()))
        auxiliary.append(float(torch.stack([g.square().sum() for g in ga if g is not None]).sum().sqrt().detach().cpu()))
        if (i+1) % 25 == 0:
            save(folder / "status.json", {"stage": "gradient_probes", "done": i+1, "total": 100, "at": utc()})
    ratios = .1 * np.asarray(observed) / np.maximum(auxiliary, 1e-12)
    coefficient = float(np.clip(np.median(ratios), .001, 1))
    save(path, {"coefficient": coefficient, "observable_norms": observed, "auxiliary_norms": auxiliary,
                "discarded_optimizer_updates": 100, "gradient_only_batches": 100, "seed": 161160,
                "later_outcomes_used": False, "spec": model.spec})
    del model, optimizer
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return coefficient


def train(folder, device):
    import torch
    from worldline_final.common import setup
    from worldline_final.data import Dataset
    from worldline_final.model import serving_state
    from worldline_final.training import (make_model, model_spec, optimizer_for, epoch_order,
                                          save_checkpoint, restore_checkpoint, step)

    if (folder / "NEURAL_COMPLETE.json").exists():
        return
    data = Dataset("fit", "R", 252)
    ids = np.flatnonzero(data.data["role"] == "fit")
    coefficient = calibrate_gradient(data, ids, device, folder)
    setup(161165)
    model = make_model(model_spec(), device)
    optimizer = optimizer_for(model)
    rng = np.random.default_rng(161165)
    order = epoch_order(ids, rng, 256)
    identity = {"objective": "MARKET_JEPA", "view": "R", "seed": 161165, "spec": model.spec,
                "plan": read(folder / "plan.json"), "data_manifest_sha256": sha(folder / "data_manifest.json"),
                "implementation_sha256": sha(Path(__file__)), "retained_passes": 1,
                "auxiliary_coefficient": coefficient}
    records, cursor = [], 0
    resume = folder / "training_resume.pt"
    if resume.exists():
        old = restore_checkpoint(resume, model, optimizer, rng, device)
        assert old["identity"] == identity
        cursor, order, records = old["cursor"], old["order"], old["records"]
    started = time.monotonic()
    for i in range(cursor, len(order)):
        before = time.monotonic()
        record = step(model, optimizer, data, order[i], "MARKET_JEPA", coefficient, i, device)
        records.append(record | {"update": i+1, "rows": len(order[i]), "seconds": time.monotonic()-before})
        if (i+1) % 50 == 0 or i+1 == len(order) or STOP:
            seconds = float(np.median([x["seconds"] for x in records[-50:]]))
            save(folder / "status.json", {"stage": "retained_one_pass", "done": i+1, "total": len(order),
                 "fit_rows": len(ids), "seconds_per_update": seconds, "eta_seconds": seconds*(len(order)-i-1),
                 "device": device, "at": utc()})
        if (i+1) % 100 == 0 or i+1 == len(order) or STOP:
            save_checkpoint(resume, model, optimizer, epoch=0, cursor=i+1, order=order, rng=rng,
                            records=records, updates=i+1, spec=model.spec, identity=identity, best=None)
        if STOP:
            return
    checkpoint = folder / "model.pt"
    torch.save({"identity": identity, "spec": model.spec, "state_dict": serving_state(model),
                "training_only": False, "source_view": "R", "source_end": str(data.source.sessions[-1])}, checkpoint)
    save(folder / "learning_curve.json", records)
    save(folder / "NEURAL_COMPLETE.json", {"at": utc(), "updates": len(order), "rows": len(ids),
         "retained_passes": 1, "device": device, "session_seconds": time.monotonic()-started,
         "model_sha256": sha(checkpoint), "reselected_on_test": False})
    save(folder / "status.json", {"stage": "neural_complete", "done": len(order), "total": len(order), "at": utc()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["annual_2024", "annual_2025", "annual_2026", "serving"])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    args = parser.parse_args()
    assert (BUILD / "authorization.json").exists()
    folder = BUILD / "folds" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    configure_fold(folder)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    prepare(folder, fold_plan(args.name))
    if not args.prepare_only:
        train(folder, args.device)


if __name__ == "__main__":
    main()
