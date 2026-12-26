"""Matched validation-only head extension; original students/results never change."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch

from .common import (
    CONFIG,
    PROJECT,
    PROPOSAL,
    RUN,
    read,
    save,
    save_torch,
    setup,
    sha,
    utc,
)
from .data import Dataset
from .model import conditional_per_row, forecast_per_row
from .readouts import Heads, conditional_error, observations, validation
from .schedule import build

ROOT = RUN / "head_convergence"


def fit(name, passes):
    setup()
    cfg = read(CONFIG)
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    datasets = {f: Dataset(f) for f in ("fit", "select")}
    raw = name.startswith("RAW_")
    values = {}
    for fold, data in datasets.items():
        if raw:
            values[fold] = np.asarray(data.data["R"])
        else:
            with np.load(RUN / f"readouts/{name}/{fold}_original.npz") as z:
                values[fold] = z["state"]
    original = torch.load(
        RUN / f"readouts/{name}/replacement_head.pt",
        map_location="cpu",
        weights_only=False,
    )
    mean, scale = original["input_mean"], original["input_scale"]
    x = {
        f: np.clip((v - mean) / scale, -10, 10).astype(np.float32)
        for f, v in values.items()
    }
    seed = int(name.split("_")[-1]) + 100000
    torch.manual_seed(seed)
    model = Heads(x["fit"].shape[1], raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    schedule = build(datasets["fit"].data["issue"], seed, 6, cfg["head_batch_size"])
    per = int(schedule["steps_per_pass"])
    cursor, curve, best, best_state = 0, [], float("inf"), None
    if (folder / "resume.pt").exists():
        saved = torch.load(folder / "resume.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        cursor, curve, best, best_state = (
            saved["cursor"],
            saved["curve"],
            saved["best"],
            saved["best_state"],
        )
    for step in range(cursor, passes * per):
        assert not (RUN / "STOP").exists()
        rows = schedule["rows"][step]
        rows = rows[rows >= 0]
        batch = observations(
            datasets["fit"], rows, np.full(len(rows), schedule["weights"][step])
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        a, b = model(torch.tensor(x["fit"][rows]), batch["f"])
        loss = (
            (
                forecast_per_row(a, batch["q"], batch["valid"], True)
                + conditional_per_row(
                    b, batch["conditional"], batch["conditional_mask"], True
                )
            )
            * batch["row_weight"]
        ).sum()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % per == 0:
            score = validation(model, x["select"], datasets["select"])
            curve.append(
                {"pass": (step + 1) // per, "step": step + 1, "validation": score}
            )
            if score < best:
                best, best_state = (
                    score,
                    {k: v.detach().clone() for k, v in model.state_dict().items()},
                )
            if len(curve) <= 2:
                old = read(RUN / f"readouts/{name}/replacement_curve.json")["records"][
                    len(curve) - 1
                ]
                assert score == old["validation"], (name, score, old)
                if len(curve) == 2:
                    for key, value in original["model"].items():
                        torch.testing.assert_close(
                            value, best_state[key], atol=0, rtol=0
                        )
                    save(
                        folder / "original_two_pass_replay.json",
                        {
                            "validation_curves_exact": True,
                            "selected_head_tensors_exact": True,
                            "repeated_optimizer_updates": 2 * per,
                        },
                    )
            save_torch(
                folder / "resume.pt",
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "cursor": step + 1,
                    "curve": curve,
                    "best": best,
                    "best_state": best_state,
                },
            )
            save_torch(
                folder / "selected.pt",
                {
                    "model": best_state,
                    "input_mean": mean,
                    "input_scale": scale,
                    "raw": raw,
                    "width": x["fit"].shape[1],
                },
            )
            save(
                folder / "curve.json",
                {
                    "records": curve,
                    "optimizer_updates": step + 1,
                    "selected": min(curve, key=lambda r: r["validation"]),
                },
            )
    print({"name": name, "passes": passes, "best": best}, flush=True)


def coordinator():
    setup()
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT / "contract.json").exists()
    cfg = read(CONFIG)
    names = [f"{a}_{s}" for s in cfg["seeds"] for a in cfg["arms"]] + [
        f"RAW_{s}" for s in cfg["seeds"]
    ]
    sources = [__file__, PROPOSAL / "HEAD_CONVERGENCE_ADDENDUM.md"]
    save(
        ROOT / "contract.json",
        {
            "at_utc": utc(),
            "sources": {
                str(__import__("pathlib").Path(p).relative_to(PROJECT)): sha(p)
                for p in sources
            },
            "original_results_sha256": sha(RUN / "results.json"),
            "original_readout_manifest_sha256": sha(
                RUN / "closed_readout_manifest.json"
            ),
            "later_scores_already_inspected": True,
            "decision_basis": "2019validation-only head convergence; matched extension, no new student fit",
        },
    )
    started = time.monotonic()
    decisions = []
    for passes in range(3, 7):
        pending, active = list(names), {}
        try:
            while pending or active:
                assert not (RUN / "STOP").exists()
                while pending and len(active) < 2:
                    name = pending.pop(0)
                    folder = ROOT / name
                    folder.mkdir(exist_ok=True)
                    log = (folder / "training.log").open("a")
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "response_student.convergence",
                            "--parent",
                            name,
                            "--passes",
                            str(passes),
                        ],
                        cwd=PROJECT,
                        env=os.environ,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    active[name] = (child, log)
                for name, (child, log) in list(active.items()):
                    code = child.poll()
                    if code is not None:
                        log.close()
                        assert code == 0, (name, code)
                        del active[name]
                save(
                    ROOT / "status.json",
                    {
                        "phase": "running",
                        "passes": passes,
                        "pending": len(pending),
                        "running": {n: p.pid for n, (p, _) in active.items()},
                        "at_utc": utc(),
                    },
                )
                time.sleep(1)
        finally:
            for child, log in active.values():
                child.terminate()
                child.wait(timeout=30)
                log.close()
        evidence = []
        for name in names:
            curve = read(ROOT / name / "curve.json")["records"]
            gain = 1 - curve[-1]["validation"] / curve[-2]["validation"]
            evidence.append(
                {
                    "parent": name,
                    "relative_gain": gain,
                    "best_at_boundary": curve[-1]["validation"]
                    == min(r["validation"] for r in curve),
                }
            )
        extend = any(
            r["relative_gain"] >= 0.005 and r["best_at_boundary"] for r in evidence
        )
        decisions.append(
            {
                "passes": passes,
                "extend": extend,
                "validation_only": True,
                "evidence": evidence,
            }
        )
        save(ROOT / "extension_decisions.json", decisions)
        if not extend:
            break
    save(
        ROOT / "complete.json",
        {
            "status": "complete",
            "head_parents": len(names),
            "final_passes": passes,
            "optimizer_updates_including_exact_replay": sum(
                read(ROOT / name / "curve.json")["optimizer_updates"] for name in names
            ),
            "replayed_original_head_updates": 24900,
            "new_student_updates": 0,
            "boundary_still_improving": extend,
            "seconds": time.monotonic() - started,
            "at_utc": utc(),
        },
    )
    save(ROOT / "status.json", {"phase": "complete", "running": {}, "pending": 0})
    print(read(ROOT / "complete.json"), flush=True)


def score():
    from .statistics import paired, score_one

    setup()
    assert read(ROOT / "complete.json")["status"] == "complete"
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    cfg, primary = read(CONFIG), {}
    summaries = {}
    for folder in sorted(ROOT.glob("*_*")):
        if not folder.is_dir() or not (folder / "selected.pt").exists():
            continue
        saved = torch.load(
            folder / "selected.pt", map_location="cpu", weights_only=False
        )
        head = Heads(saved["width"], saved["raw"])
        head.load_state_dict(saved["model"])
        head.eval()
        predictions, errors = {}, {}
        with torch.no_grad():
            for fold, data in datasets.items():
                if saved["raw"]:
                    state = np.asarray(data.data["R"])
                else:
                    with np.load(
                        RUN / f"readouts/{folder.name}/{fold}_original.npz"
                    ) as z:
                        state = z["state"]
                state = np.clip(
                    (state - saved["input_mean"]) / saved["input_scale"], -10, 10
                ).astype(np.float32)
                forecast = np.empty((len(state), 8), np.float32)
                conditional = np.empty((len(state), 4), np.float32)
                for i in range(0, len(state), 256):
                    rows = np.arange(i, min(i + 256, len(state)))
                    batch = observations(data, rows)
                    a, b = head(torch.tensor(state[rows]), batch["f"])
                    forecast[rows] = (
                        a.numpy() * data.norm["target_scale"]
                        + data.norm["target_center"]
                    )
                    conditional[rows] = conditional_error(b, batch)
                predictions[fold], errors[fold] = forecast, conditional
                np.savez_compressed(
                    folder / f"{fold}_predictions.npz",
                    forecast=forecast,
                    conditional_mse=conditional,
                )
        label = folder.name + "_convergence"
        summaries[folder.name] = score_one(
            label,
            predictions,
            errors,
            datasets,
            read(RUN / "results.json")["df"],
            primary,
        )
    comparisons = {}
    for left, right in (("J", "D"), ("J", "F"), ("F", "D"), ("P", "D")):
        a = np.stack(
            [primary[f"{left}_{s}_convergence"]["conditional"] for s in cfg["seeds"]]
        )
        b = np.stack(
            [primary[f"{right}_{s}_convergence"]["conditional"] for s in cfg["seeds"]]
        )
        dates = primary[f"{left}_{cfg['seeds'][0]}_convergence"]["issues"]
        comparisons[f"{left}_vs_{right}"] = paired(
            a, b, dates, 126, 0.975 if left == "J" else 0.95, 5000
        )
    table = {
        arm: float(
            np.mean(
                [
                    summaries[f"{arm}_{s}"]["folds"]["development"]["fit"]["years"][
                        "all"
                    ]["conditional_mse_composite"]
                    for s in cfg["seeds"]
                ]
            )
        )
        for arm in cfg["arms"]
    }
    save(
        ROOT / "results.json",
        {
            "scope": "post-inspection validation-only optimization sensitivity; original primary result unchanged",
            "comparisons": comparisons,
            "arm_conditional_mse": table,
            "optimizer_updates_in_score": 0,
            "main_student_updates": 0,
        },
    )
    print(read(ROOT / "results.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent")
    parser.add_argument("--passes", type=int)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.parent:
        fit(args.parent, args.passes)
    elif args.score:
        score()
    else:
        coordinator()
