"""Finite post-selection exports and fair readouts; never extend student training."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

from behavior_completion.common import RUN as OLD
from response_function_v2.controls import obs, obs_mask
from response_function_v2.common import RUN as TEACHER_BASE
from response_function_v3.geometry import qr_fit

from .common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from .data import Dataset
from .teachers import Teacher


def references(datasets):
    teacher = Teacher("F")
    normal = read(TEACHER_BASE / "data/normalization.json")
    view = datasets["fit"].view
    folder = RUN / "references"
    folder.mkdir(exist_ok=True)
    old = OLD / "parents/SUP-R_141145"
    for fold, data in datasets.items():
        raw = data.data
        n = len(raw["issue"])
        error = np.empty((n, 4), np.float32)
        # A function estimated from past observed pairs only, evaluated later
        # at realized drivers. It is not a marginal return forecast.
        for t in np.unique(raw["issue"]):
            ids = np.flatnonzero(raw["issue"] == t)
            assets = raw["asset"][ids]
            f = np.asarray(view.arrays["context"][t - 125 : t, :3], float)
            good_f = np.isfinite(f).all(1)
            f = np.where(
                good_f[:, None],
                (f - normal["factor_center"]) / normal["factor_scale"],
                0,
            )
            y = np.stack(
                (
                    np.asarray(view.arrays["stock"][t - 125 : t, assets, 0], float).T
                    / raw["return_scale"][ids, None],
                    np.log(
                        np.asarray(
                            view.arrays["comparable_volume"][t - 125 : t, assets], float
                        ).T
                        / raw["volume_mean"][ids, None]
                    ),
                ),
                -1,
            )
            mask = np.isfinite(y) & good_f[None, :, None]
            y = np.where(mask, y, 0)
            basis = np.broadcast_to(
                teacher.basis(f) @ teacher.white, (len(ids), 125, 10)
            )
            gamma = qr_fit(
                basis, obs(y), obs_mask(mask), teacher.penalty, teacher.prior[:, :4]
            )[0]
            predicted = (
                teacher.basis(np.asarray(raw["f"][ids])) @ teacher.white
            ) @ gamma
            difference = (
                (predicted - obs(raw["y"][ids])) / data.norm["conditional_scale"]
            ) ** 2
            m = obs_mask(raw["mask"][ids])
            counts = m.sum(1)
            error[ids] = np.divide(
                (difference * m).sum(1),
                counts,
                out=np.full((len(ids), 4), np.nan),
                where=counts > 0,
            )
        np.savez_compressed(
            folder / f"{fold}_historical_quadratic.npz", conditional_mse=error
        )
        with np.load(old / f"{fold}_outputs.npz") as z:
            forecast = z["observable"][raw["original_rows"]]
        np.savez_compressed(folder / f"{fold}_legacy_SUP_R.npz", forecast=forecast)
    save(
        folder / "complete.json",
        {
            "status": "complete",
            "optimizer_updates": 0,
            "source_sha256": sha(__file__),
            "historical_quadratic_penalty": teacher.penalty,
            "legacy_model": "SUP-R_141145, unchanged old training rows/budget; contextual reference, not a matched target arm",
            "files": {p.name: sha(p) for p in folder.glob("*.npz")},
        },
    )


def main():
    setup()
    cfg = read(CONFIG)
    assert read(RUN / "campaign_complete.json")["status"] == "complete"
    assert not (RUN / "evaluation_complete.json").exists()
    sources = [
        PROJECT / "code/research/response_student" / name
        for name in ("evaluate.py", "readouts.py", "statistics.py")
    ]
    save(
        RUN / "evaluation_contract.json",
        {
            "at_utc": utc(),
            "sources": {str(p.relative_to(PROJECT)): sha(p) for p in sources},
            "student_selected_pointers": {
                str(p.relative_to(PROJECT)): sha(p)
                for p in (RUN / "parents").glob("*/selected.json")
            },
            "all_student_weights_and_budgets_fixed_before_later_scores": True,
        },
    )
    names = [f"{arm}_{seed}" for seed in cfg["seeds"] for arm in cfg["arms"]]
    names.extend(f"RAW_{seed}" for seed in cfg["seeds"])
    pending, active = names.copy(), {}
    started = time.monotonic()
    try:
        while pending or active:
            assert not (RUN / "STOP").exists(), "Stop requested"
            while pending and len(active) < 2:
                name = pending.pop(0)
                folder = RUN / "readouts" / name
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "complete.json").exists():
                    continue
                log = (folder / "readout.log").open("a")
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "response_student.readouts",
                        "--parent",
                        name,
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
                RUN / "evaluation_status.json",
                {
                    "phase": "running",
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
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    references(datasets)
    save(
        RUN / "evaluation_complete.json",
        {
            "status": "complete",
            "readouts": len(names),
            "head_optimizer_updates": sum(
                read(RUN / f"readouts/{name}/complete.json")["head_optimizer_updates"]
                for name in names
            ),
            "coordinator_seconds": time.monotonic() - started,
            "new_student_updates": 0,
            "automatic_followon_training": False,
            "at_utc": utc(),
        },
    )
    save(
        RUN / "evaluation_status.json",
        {"phase": "complete", "running": {}, "pending": 0, "at_utc": utc()},
    )
    print(read(RUN / "evaluation_complete.json"), flush=True)


if __name__ == "__main__":
    main()
