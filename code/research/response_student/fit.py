"""Finite complete-pass student fits, exact resume, validation-only selection."""

from __future__ import annotations

import argparse
import hashlib
import signal
import time

import numpy as np
import torch

from .common import CONFIG, RUN, check_contract, read, save, save_torch, setup, sha, utc
from .data import Dataset
from .model import forecast_per_row, initialize, update

STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(value.detach().numpy().tobytes())
    return digest.hexdigest()


def selection_score(model, data):
    assets = np.asarray(data.data["asset"])
    issues = np.asarray(data.data["issue"])
    allowed = data.view.fit[assets]
    per_date = []
    model.eval()
    with torch.no_grad():
        for issue in np.unique(issues[allowed]):
            ids = np.flatnonzero(allowed & (issues == issue))
            values = []
            for start in range(0, len(ids), 128):
                batch = data.batch(ids[start : start + 128])
                result = model.serve(batch["history"], batch["f"])
                issued = forecast_per_row(
                    result["forecast"], batch["q"], batch["valid"]
                )
                from .model import conditional_per_row

                conditional = conditional_per_row(
                    result["conditional"],
                    batch["conditional"],
                    batch["conditional_mask"],
                )
                values.extend((0.5 * issued + 0.5 * conditional).numpy())
            per_date.append(np.mean(values))
    score = float(np.mean(per_date))
    assert np.isfinite(score)
    return score


def load_schedule(seed):
    with np.load(RUN / f"schedules/{seed}.npz") as value:
        return {k: value[k] for k in value.files}


def pack(model, optimizer, cursor, weight, curve, best, contract):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cursor": cursor,
        "weight": weight,
        "curve": curve,
        "best": best,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "contract_sha256": contract,
    }


def restore(saved, model, optimizer):
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    np.random.set_state(saved["numpy_rng"])


def fit(arm, seed, passes):
    setup()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    cfg = read(CONFIG)
    assert (
        arm in cfg["arms"] and seed in cfg["seeds"] and passes <= cfg["maximum_passes"]
    )
    contract = check_contract()
    folder = RUN / f"parents/{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    data, validation = Dataset("fit"), Dataset("select")
    schedule = load_schedule(seed)
    per = int(schedule["steps_per_pass"])
    model, opt = initialize(seed, np.load(RUN / "teacher/queries.npy"))
    cursor, weight, curve, best = 0, 0.0, [], {"score": float("inf"), "step": None}
    if (folder / "resume.pt").exists():
        saved = torch.load(folder / "resume.pt", map_location="cpu", weights_only=False)
        assert saved["contract_sha256"] == contract
        restore(saved, model, opt)
        cursor, weight, curve, best = (
            saved["cursor"],
            saved["weight"],
            saved["curve"],
            saved["best"],
        )
    else:
        save(
            folder / "initial.json",
            {
                "tensor_sha256": tensor_digest(model.state_dict()),
                "schedule_sha256": sha(RUN / f"schedules/{seed}.npz"),
                "contract_sha256": contract,
                "seed": seed,
                "arm": arm,
            },
        )
    started = time.monotonic()
    active_before = (
        read(folder / "status.json").get("total_active_seconds", 0)
        if (folder / "status.json").exists()
        else 0
    )
    for step in range(cursor, passes * per):
        rows = schedule["rows"][step]
        rows = rows[rows >= 0]
        batch = data.batch(rows, arm, np.full(len(rows), schedule["weights"][step]))
        weight, diagnostics = update(
            model, opt, batch, arm, weight, step, diagnostic=step % 1000 == 0
        )
        cursor = step + 1
        if step == 20:
            save(
                folder / "auxiliary_calibration.json",
                {"fit_only": True, "at_step": step, **diagnostics},
            )
        if cursor % 500 == 0:
            save(
                folder / "progress.json",
                {
                    "step": cursor,
                    "passes": cursor / per,
                    "at_utc": utc(),
                    **diagnostics,
                },
            )
            print(
                {
                    "parent": folder.name,
                    "step": cursor,
                    "passes": round(cursor / per, 3),
                    **diagnostics,
                },
                flush=True,
            )
        if cursor % per == 0:
            score = selection_score(model, validation)
            curve.append(
                {
                    "step": cursor,
                    "pass": cursor // per,
                    "validation": score,
                    "training": diagnostics,
                }
            )
            if score < best["score"]:
                best = {"score": score, "step": cursor}
            saved = pack(model, opt, cursor, weight, curve, best, contract)
            file = folder / f"pass_{cursor // per}.pt"
            save_torch(file, saved)
            if cursor == best["step"]:
                save(
                    folder / "selected.json",
                    {"file": file.name, "sha256": sha(file), "step": cursor},
                )
            save(folder / "curve.json", {"records": curve, "best": best})
            print(
                {
                    "parent": folder.name,
                    "pass": cursor // per,
                    "validation": score,
                    "best": best,
                },
                flush=True,
            )
        if cursor % 500 == 0 or cursor % per == 0 or STOP or (RUN / "STOP").exists():
            save_torch(
                folder / "resume.pt",
                pack(model, opt, cursor, weight, curve, best, contract),
            )
        if STOP or (RUN / "STOP").exists():
            save(folder / "stopped.json", {"cursor": cursor, "at_utc": utc()})
            return 75
    save(
        folder / "status.json",
        {
            "phase": "round_complete",
            "step": cursor,
            "passes": cursor // per,
            "total_active_seconds": active_before + time.monotonic() - started,
            "selected_step": best["step"],
            "selection_loss": best["score"],
            "optimizer_updates": cursor,
            "at_utc": utc(),
            "arm": arm,
            "seed": seed,
        },
    )
    return 0


def load_selected(name):
    folder = RUN / "parents" / name
    pointer = read(folder / "selected.json")
    assert sha(folder / pointer["file"]) == pointer["sha256"]
    value = torch.load(folder / pointer["file"], map_location="cpu", weights_only=False)
    model, _ = initialize(
        int(name.split("_")[-1]), np.load(RUN / "teacher/queries.npy")
    )
    model.load_state_dict(value["model"])
    model.eval()
    return model, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--passes", type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(fit(args.arm, args.seed, args.passes))
