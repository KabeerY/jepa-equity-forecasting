"""Preserve the frozen local controller, importing owned cloud jobs at demand."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import time
import zipfile

from worldline_final import campaign, fit
from worldline_final.common import PROJECT, RUN, read, save, sha, utc

_local_train = fit.train_to


def verify_import(folder, item, passes):
    name = fit.parent_id(item)
    receipt = read(folder / "cloud_receipt.json")
    if receipt["identity"] != item or receipt["parent"] != name:
        raise ValueError("Cloud checkpoint belongs to a different model identity")
    if receipt["later_outcomes_opened"] or receipt["qualification"]["status"] != "pass":
        raise ValueError("Unqualified cloud artifact")
    if receipt["qualification"]["transport_manifest_sha256"] != read(RUN / "cloud_assignments.json")["transport_manifest_sha256"]:
        raise ValueError("Cloud payload differs from the authorized transport")
    for relative, digest in receipt["files"].items():
        if Path(relative).name != relative or sha(folder / relative) != digest:
            raise ValueError("Cloud artifact hash mismatch")
    status = receipt["status"]
    if status != read(folder / "status.json") or status["status"] != "complete_budget":
        raise ValueError("Cloud completion status mismatch")
    if status["completed_passes"] < passes or status["optimizer_updates"] < 1:
        raise ValueError("Cloud job has not reached the common budget")
    if len(status["curves"]) != status["completed_passes"]:
        raise ValueError("Cloud learning curve is incomplete")
    steps = (status["fit_rows"] + status["batch_size"] - 1) // status["batch_size"]
    if status["optimizer_updates"] != steps * status["completed_passes"]:
        raise ValueError("Cloud fit did not complete every eligible row per pass")
    import torch
    from worldline_final.model import ForecastModel, TrainingModel
    from worldline_final.training import optimizer_for
    target_normal = read(RUN / "target_normalization.json")
    for filename in ("best_serving.pt", "best_response.pt", "resume.pt"):
        checkpoint = torch.load(folder / filename, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != item:
            raise ValueError("Cloud weight identity mismatch")
        state = checkpoint.get("state_dict", checkpoint.get("model"))
        if not all(bool(torch.isfinite(v).all()) for v in state.values()):
            raise ValueError("Nonfinite cloud checkpoint")
        model = (TrainingModel(item["spec"], target_normal) if filename == "resume.pt"
                 else ForecastModel(item["spec"]))
        model.load_state_dict(state, strict=True)
        if filename == "resume.pt":
            if checkpoint["updates"] != status["optimizer_updates"] or checkpoint["epoch"] != status["completed_passes"]:
                raise ValueError("Cloud optimizer cursor disagrees with completion status")
            if "cuda_rng_states" not in checkpoint:
                raise ValueError("Cloud checkpoint lacks device RNG state")
            optimizer_for(model).load_state_dict(checkpoint["optimizer"])
    return status


def owned_train(item, passes, stage, device="mps"):
    assignments = read(RUN / "cloud_assignments.json")
    name = fit.parent_id(item)
    if name not in assignments["parents"]:
        return _local_train(item, passes, stage, device=device)
    folder = RUN / "parents" / name
    if (folder / "cloud_receipt.json").exists() and read(folder / "status.json")["completed_passes"] >= passes:
        result = verify_import(folder, item, passes)
        fit.register(item, stage)
        return result
    inbox = RUN / "cloud_inbox"
    inbox.mkdir(exist_ok=True)
    save(RUN / "cloud_wait.json", {"at": utc(), "parent": name,
         "passes": passes, "state": "waiting for the assigned Kaggle fit; no local duplicate"})
    started = time.monotonic()
    archive = inbox / (name + ".zip")
    ready = False
    last_archive = None
    while not ready:
        if fit.STOP_REQUESTED or (RUN / "PAUSE_REQUESTED").exists():
            return {"status": "paused"}
        if time.monotonic() - started > 12 * 3600:
            raise RuntimeError("Cloud receipt deadline reached; safe stop without duplicate fitting")
        if archive.exists():
            digest = sha(archive)
            if digest != last_archive:
                with zipfile.ZipFile(archive) as z:
                    receipt_entry = name + "/cloud_receipt.json"
                    import json
                    candidate = json.loads(z.read(receipt_entry))
                last_archive = digest
                ready = candidate["status"]["completed_passes"] >= passes
                if not ready:
                    save(RUN / "cloud_wait.json", {"at": utc(), "parent": name,
                         "passes": passes, "received_passes": candidate["status"]["completed_passes"],
                         "state": "common extension requires continuation on its assigned GPU"})
        if ready:
            break
        time.sleep(5)
    staged = RUN / "cloud_import_staging" / name
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            relative = Path(entry.filename)
            if len(relative.parts) != 2 or relative.parts[0] != name or relative.name in (".", ".."):
                raise ValueError("Unexpected cloud archive path")
        z.extractall(staged)
    result = verify_import(staged / name, item, passes)
    if folder.exists():
        if not (folder / "cloud_receipt.json").exists():
            raise ValueError("A local parent already exists; refusing to overwrite it")
        old_passes = read(folder / "status.json")["completed_passes"]
        old = RUN / "cloud_prior_budgets" / (name + "_passes" + str(old_passes))
        old.parent.mkdir(parents=True, exist_ok=True)
        if old.exists():
            raise ValueError("Previous cloud budget is already archived")
        folder.replace(old)
    (staged / name).replace(folder)
    fit.register(item, stage)
    fit.update_ledger(name, status=result["status"], completed_passes=result["completed_passes"],
                      optimizer_updates=result["optimizer_updates"], device="cuda",
                      last_update=utc(), cloud_receipt_sha256=sha(folder / "cloud_receipt.json"))
    save(RUN / "cloud_wait.json", {"at": utc(), "parent": name, "state": "imported"})
    return result


def main():
    campaign.verify_freeze()
    assert (RUN / "cloud_assignments.json").exists()
    fit.train_to = owned_train
    campaign.main()


if __name__ == "__main__":
    main()
