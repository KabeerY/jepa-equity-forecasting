"""Finite Kaggle jobs: qualify CUDA first, then use the frozen learner."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch

from worldline_final import fit, training
from worldline_final.common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from worldline_final.model import to_device
from .adapter import (configure_cuda, equal_state, fit_dataset, restore_cuda_checkpoint,
                      save_cuda_checkpoint, verify_payload)

CASES = (("attention", "SUP"), ("attention", "PRIOR_JEPA"),
         ("gru", "SUP"), ("tcn", "SUP"))
Q = RUN / "cloud_qualification"


def parity(backbone, objective):
    setup(171170)
    data, ids = fit_dataset("R")
    rows = ids[np.linspace(0, len(ids) - 1, 8, dtype=int)]
    cpu = training.make_model(training.model_spec(backbone=backbone), "cpu")
    gpu = copy.deepcopy(cpu).to("cuda")
    answers = []
    for model, device in ((cpu, "cpu"), (gpu, "cuda")):
        batch, future = data.batch(rows, device), data.future(rows, device)
        loss, stats = model.loss(batch, future, objective, .1 if objective != "SUP" else 0.)
        loss.backward()
        gradients = torch.cat([p.grad.detach().cpu().flatten()
                              for p in model.parameters() if p.grad is not None])
        answers.append((float(loss.detach().cpu()), gradients,
                        stats["output"]["location"].detach().cpu()))
    a, b = answers
    relative = float((a[1] - b[1]).norm() / a[1].norm().clamp_min(1e-8))
    location = float((a[2] - b[2]).abs().max())
    result = {"backbone": backbone, "objective": objective,
              "cpu_loss": a[0], "cuda_loss": b[0],
              "gradient_relative_L2": relative, "max_location_error": location,
              "pass": relative < .005 and location < 2e-5 and abs(a[0] - b[0]) < 2e-4}
    if not result["pass"]:
        raise RuntimeError(f"Real-data CUDA parity failed: {result}")
    return result


def resume_phase(args):
    configure_cuda()
    setup(171171)
    model = training.make_model(training.model_spec(backbone=args.backbone), "cuda")
    opt = training.optimizer_for(model)
    data, ids = fit_dataset("R")
    rng = np.random.default_rng(171171)
    order = training.epoch_order(ids[:96], rng, 8)
    identity = {"scope": "discarded CUDA qualification", "backbone": args.backbone,
                "objective": args.objective}
    name = args.backbone + "_" + args.objective
    partial = Q / (name + "_partial.pt")
    cursor, records = 0, []
    if args.phase == "resumed":
        state = restore_cuda_checkpoint(partial, model, opt, rng, "cuda")
        cursor, order, records = state["cursor"], state["order"], state["records"]
    stop = 6 if args.phase == "partial" else 12
    for i in range(cursor, stop):
        value = training.step(model, opt, data, order[i], args.objective,
                              .1 if args.objective != "SUP" else 0., 100 + i, "cuda")
        # Exercise device RNG explicitly, even though current encoders use no dropout.
        value["cuda_rng_probe"] = torch.rand(3, device="cuda").cpu().tolist()
        records.append(value)
    path = partial if args.phase == "partial" else Q / (name + "_" + args.phase + ".pt")
    save_cuda_checkpoint(path, model, opt, epoch=0, cursor=stop, order=order,
                         rng=rng, records=records, updates=stop, spec=model.spec,
                         identity=identity, best={})


def timed(backbone, objective, steps=60, warmup=20):
    configure_cuda()
    setup(171172)
    data, ids = fit_dataset("R")
    model = training.make_model(training.model_spec(backbone=backbone), "cuda")
    opt = training.optimizer_for(model)
    order = training.epoch_order(ids, np.random.default_rng(171172), 256)
    times = []
    for i in range(warmup + steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        training.step(model, opt, data, order[i], objective,
                      .1 if objective != "SUP" else 0., 100 + i, "cuda")
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - start)
    return {"backbone": backbone, "objective": objective, "batch": 256,
            "real_memmap_assembly_included": True,
            "median_ms": 1000 * statistics.median(times),
            "p90_ms": 1000 * float(np.quantile(times, .9)),
            "discarded_updates": warmup + steps,
            "GPU": torch.cuda.get_device_name(0)}


def child(*options, gpu="0"):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen([sys.executable, "-B", "-m", "worldline_cloud.worker", *options],
                            env=env)


def qualify():
    manifest = verify_payload()
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("This two-worker plan requires two free CUDA GPUs")
    configure_cuda()
    results = []
    for backbone, objective in CASES:
        result = parity(backbone, objective)
        for phase in ("reference", "partial", "resumed"):
            job = child("--phase", phase, "--backbone", backbone, "--objective", objective)
            if job.wait() != 0:
                raise RuntimeError(f"CUDA continuation failed: {backbone}/{objective}/{phase}")
        name = backbone + "_" + objective
        a = torch.load(Q / (name + "_reference.pt"), map_location="cpu", weights_only=False)
        b = torch.load(Q / (name + "_resumed.pt"), map_location="cpu", weights_only=False)
        keys = ("model", "optimizer", "rng", "torch_rng", "cuda_rng_states",
                "python_rng", "numpy_legacy_rng", "order", "cursor", "records")
        result["fresh_process_exact_resume"] = all(equal_state(a[k], b[k]) for k in keys)
        if not result["fresh_process_exact_resume"]:
            raise RuntimeError(f"Exact CUDA resume failed: {name}")
        results.append(result)
        print(json.dumps(result), flush=True)
    jobs = [child("--benchmark", "--backbone", backbone, "--result", str(Q / (backbone + "_timing.json")), gpu=i)
            for i, backbone in enumerate(("gru", "tcn"))]
    if any(job.wait() != 0 for job in jobs):
        raise RuntimeError("Concurrent two-GPU pipeline check failed")
    report = {"at": utc(), "status": "pass", "cases": results,
              "transport_manifest_sha256": sha(PROJECT / "transport_manifest.json"),
              "real_pipeline_timing": [read(Q / (name + "_timing.json")) for name in ("gru", "tcn")],
              "discarded_optimizer_updates": 256,
              "candidate_fits": 0, "later_outcomes_opened": False,
              "torch": torch.__version__, "CUDA": torch.version.cuda,
              "visible_GPUs": torch.cuda.device_count()}
    save(Q / "PASS.json", report)
    print(json.dumps(report, indent=2), flush=True)


def export_job(name):
    folder = RUN / "parents" / name
    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    status = read(folder / "status.json")
    assert status["status"] == "complete_budget"
    receipt = {"at": utc(), "parent": name, "identity": status["identity"],
               "status": status, "files": {p.name: sha(p) for p in files},
               "qualification": read(Q / "PASS.json"), "later_outcomes_opened": False}
    save(folder / "cloud_receipt.json", receipt)
    out = PROJECT.parent / "outputs"
    out.mkdir(exist_ok=True)
    final = out / (name + ".zip")
    temp = out / (name + ".tmp.zip")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files + [folder / "cloud_receipt.json"]:
            z.write(p, name + "/" + p.name)
    temp.replace(final)
    print(json.dumps({"completed_parent": name, "output": str(final), "bytes": final.stat().st_size}), flush=True)


def jobs(path):
    configure_cuda()
    verify_payload()
    if read(Q / "PASS.json")["status"] != "pass":
        raise RuntimeError("CUDA qualification is required")
    for job in read(path)["jobs"]:
        item = job["identity"]
        assert fit.parent_id(item) == job["parent"]
        assert job["passes"] in range(12, 25)
        result = fit.train_to(item, job["passes"], job["stage"], device="cuda")
        if result["status"] != "complete_budget":
            raise RuntimeError(f"Remote job stopped before completion: {job['parent']}")
        export_job(job["parent"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("reference", "partial", "resumed"))
    p.add_argument("--backbone", default="attention")
    p.add_argument("--objective", default="SUP")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--result", type=Path)
    p.add_argument("--jobs", type=Path)
    args = p.parse_args()
    if args.phase:
        resume_phase(args)
    elif args.benchmark:
        save(args.result, timed(args.backbone, args.objective))
    elif args.jobs:
        jobs(args.jobs)
    else:
        qualify()


if __name__ == "__main__":
    main()
