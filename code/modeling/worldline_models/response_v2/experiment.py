"""Fixed-budget CPU fitting, stateless sampling and complete resumable checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import resource
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .artifacts import write_json
from .cases import CaseBook, OutcomeBook
from .objectives import paired_loss, query_weights
from .qualification import authorize_fit
from .schema import digest
from .system import ForecastSystem
from .training import source_hash


@dataclass(frozen=True)
class FitConfig:
    arm: str
    seed: int = 61111
    steps: int = 500
    batch_dates: int = 8
    scenarios: int = 32
    warmup: int = 200
    calibration_batches: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    norm_cap: float = 1.0
    conditional_weight: float = 0.50
    through: str = "2018-12-31"
    checkpoint_every: int = 25

    def __post_init__(self):
        if self.steps < 1 or not 0 <= self.warmup < self.steps:
            raise ValueError("Invalid fixed fitting/warm-up budget")
        if (
            min(self.batch_dates, self.calibration_batches, self.checkpoint_every) < 1
            or self.scenarios < 2
        ):
            raise ValueError("Invalid batch/checkpoint/scenario count")


def initialize(seed: int) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def runtime() -> dict:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
        "precision": "float32",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
    }


def sampler(origins: np.ndarray, config: FitConfig, step: int, *, namespace: int = 0) -> np.ndarray:
    rng = np.random.default_rng([config.seed, step, 61112051, namespace])
    return rng.choice(origins, size=config.batch_dates, replace=len(origins) < config.batch_dates)


def case_contract(
    cases: CaseBook, outcomes: OutcomeBook, origins: np.ndarray, through: str
) -> dict:
    """Hash actual common labels/masks, not just a caller-supplied authorization flag."""
    h = hashlib.sha256()
    records = []
    for t in origins:
        packet = outcomes.packet(int(t))
        names = np.flatnonzero(cases.fit_assets)
        labels = outcomes.batch(np.asarray([t]), names, through=through)
        for value in (packet[0][names], packet[1], labels.valid.numpy(), packet[4][names]):
            array = np.ascontiguousarray(value)
            h.update(str((array.dtype, array.shape)).encode())
            h.update(array.tobytes())
        records.append(
            {"origin": cases.features.panel.sessions[t], "eligible_names": int(labels.valid.sum())}
        )
    return {
        "origins": records,
        "target_mask_availability_sha256": h.hexdigest(),
        "security_ids": [
            name for name, allowed in zip(cases.asset_ids, cases.fit_assets, strict=True) if allowed
        ],
        "through": through,
        "maturity_sessions": 21,
        "target": "capital per original share; ordinary dividends excluded",
        "paired_leads": [0, 1],
        "sampling_unit": "same-target origin-date panel",
    }


def _norm(loss, parameters) -> float:
    if not parameters or not loss.requires_grad:
        return 0.0
    gradient = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    squared = sum(float(g.detach().double().square().sum()) for g in gradient if g is not None)
    return squared**0.5


def calibrate_auxiliary(model, cases, outcomes, origins, correlations, config) -> dict:
    shared = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad
        and name.startswith(("core.asset.", "core.market.", "core.fuse.", "core.value_map."))
    ]
    measurements, ratios = [], []
    for k in range(config.calibration_batches):
        selected = sampler(origins, config, config.warmup, namespace=k + 1)
        proper, aux, support = paired_loss(
            model,
            cases,
            outcomes,
            selected,
            correlations,
            step=config.warmup + k,
            seed=config.seed,
            through=config.through,
            count=config.scenarios,
            conditional_weight=config.conditional_weight,
        )
        proper_norm, aux_norm = _norm(proper, shared), _norm(aux, shared)
        supported = sum(v["supported_assets"] for v in support["leads"])
        measurements.append(
            {"proper_norm": proper_norm, "auxiliary_norm": aux_norm, "supported_assets": supported}
        )
        if (
            np.isfinite(proper_norm)
            and np.isfinite(aux_norm)
            and aux_norm > 1e-12
            and supported > 0
        ):
            ratios.append(0.25 * proper_norm / aux_norm)
    if model.arm in ("D0", "A0") or not getattr(model, "embedding_active", True):
        return {"status": "no_embedding_objective", "weight": 0.0, "measurements": measurements}
    if not ratios:
        return {
            "status": "failed_vanished_or_unsupported_objective",
            "weight": 0.0,
            "measurements": measurements,
        }
    raw = float(np.median(ratios))
    return {
        "status": "calibrated" if 0.001 <= raw <= 100 else "failed_saturated_weight",
        "weight": float(np.clip(raw, 0.001, 100)),
        "unclipped_weight": raw,
        "target_shared_gradient_ratio": 0.25,
        "measurements": measurements,
    }


def save_fit_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    completed: int,
    contract: dict,
    calibration: dict | None,
    elapsed: float,
    records: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "response_v2_full_checkpoint_v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "completed_steps": completed,
        "scheduler": {
            "kind": "constant",
            "last_step": completed,
            "learning_rates": [v["lr"] for v in optimizer.param_groups],
        },
        "sampler": {
            "definition": "numpy SeedSequence(seed,step,61112051,namespace)",
            "cursor": completed,
        },
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
        "precision": {"dtype": "float32", "grad_scaler": None},
        "contract": contract,
        "contract_hash": digest(contract),
        "auxiliary_calibration": calibration,
        "elapsed_optimization_seconds": elapsed,
        "records": records,
        "rolling_buffers": {},
        "display_calibration": None,
    }
    temporary = path.with_suffix(".temporary")
    with temporary.open("wb") as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)
    write_json(
        path.with_name("progress.json"),
        {
            "completed_steps": completed,
            "planned_steps": contract["config"]["steps"],
            "arm": contract["config"]["arm"],
            "seed": contract["config"]["seed"],
            "elapsed_optimization_seconds": elapsed,
        },
    )


def load_fit_checkpoint(path: Path, *, model, optimizer, contract: dict) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("contract_hash") != digest(contract) or payload.get("contract") != contract:
        raise ValueError(
            "Checkpoint computation, data, cases, transforms, configuration or runtime differs"
        )
    if payload["sampler"]["cursor"] != payload["completed_steps"]:
        raise ValueError("Checkpoint sampler cursor differs")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    return payload


def fit(
    cases: CaseBook,
    outcomes: OutcomeBook,
    origins: np.ndarray,
    correlations: dict,
    config: FitConfig,
    output: Path,
    *,
    data_contract: dict,
    stop_after: int | None = None,
    project: Path | None = None,
    model_factory=None,
    extra_contract: dict | None = None,
) -> dict:
    """Run/resume one fit; queue stages can reuse it by its complete computation hash.

    The public command supplies a data contract freshly derived by the input loader.
    Financial arrays are checked again against the fully recomputed manifest here.
    """
    authorize_fit(cases, data_contract, project=project)
    if model_factory is not None and extra_contract is None:
        raise ValueError("An extra model computation requires its explicit experiment contract")
    if not len(origins):
        raise ValueError("No common fit-date panels")
    initialize(config.seed)
    model = (
        ForecastSystem(cases.transforms, config.arm) if model_factory is None else model_factory()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    contract = {
        "config": asdict(config),
        "code_hash": source_hash(),
        "runtime": runtime(),
        "data": data_contract,
        "cases": case_contract(cases, outcomes, origins, config.through),
        "transforms": cases.transforms.to_dict(),
        "transforms_hash": cases.transforms.content_hash,
        "correlations": correlations,
        "query_definitions": query_weights(tuple(np.asarray(cases.asset_ids)[cases.fit_assets])),
        "scope": "constructed_engineering_not_financial_skill"
        if cases.features.panel.evidence == "synthetic_fixture"
        else "qualified_retrospective_financial_forecast_study",
    }
    if config.arm == "A4":
        contract["prior_model"] = cases.prior_manifest()
    if extra_contract is not None:
        contract["extra_computation"] = extra_contract
    fit_hash = digest(contract)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "fit_contract.json", contract, immutable=True)
    checkpoint = output / "last.pt"
    completed, elapsed, records, calibration = 0, 0.0, [], None
    if checkpoint.exists():
        saved = load_fit_checkpoint(checkpoint, model=model, optimizer=optimizer, contract=contract)
        completed, elapsed = saved["completed_steps"], saved["elapsed_optimization_seconds"]
        records, calibration = saved["records"], saved["auxiliary_calibration"]
    if completed > config.steps:
        raise ValueError("Checkpoint exceeds the fixed fitting budget")
    final_step = config.steps if stop_after is None else min(config.steps, stop_after)
    last_save = time.perf_counter()
    model.train()
    for step in range(completed, final_step):
        start = time.perf_counter()
        if step == config.warmup and calibration is None:
            calibration = calibrate_auxiliary(model, cases, outcomes, origins, correlations, config)
        selected = sampler(origins, config, step)
        proper, aux, support = paired_loss(
            model,
            cases,
            outcomes,
            selected,
            correlations,
            step=step,
            seed=config.seed,
            through=config.through,
            count=config.scenarios,
            conditional_weight=config.conditional_weight,
        )
        weight = 0.0 if calibration is None else calibration["weight"]
        loss = proper + weight * aux
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training objective; last completed checkpoint retained")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.norm_cap, error_if_nonfinite=True
        )
        optimizer.step()
        model.update_teacher()
        elapsed += time.perf_counter() - start
        completed = step + 1
        records.append(
            {
                "step": completed,
                "proper": float(proper.detach()),
                "auxiliary": float(aux.detach()),
                "total": float(loss.detach()),
                "auxiliary_weight": weight,
                "gradient_norm_before_clip": float(norm),
                **support,
            }
        )
        if (
            completed % config.checkpoint_every == 0
            or completed == final_step
            or time.perf_counter() - last_save >= 240
        ):
            if source_hash() != contract["code_hash"]:
                raise ValueError(
                    "Source changed during fitting; do not publish a mixed-code checkpoint"
                )
            save_fit_checkpoint(
                checkpoint,
                model=model,
                optimizer=optimizer,
                completed=completed,
                contract=contract,
                calibration=calibration,
                elapsed=elapsed,
                records=records,
            )
            progress = {
                "fit_hash": fit_hash,
                "arm": config.arm,
                "seed": config.seed,
                "completed_steps": completed,
                "planned_steps": config.steps,
                "elapsed_optimization_seconds": elapsed,
                "auxiliary_calibration": calibration,
                "last_record": records[-1],
            }
            write_json(output / "progress.json", progress)
            last_save = time.perf_counter()
    result = {
        "fit_hash": fit_hash,
        "arm": config.arm,
        "seed": config.seed,
        "completed_steps": completed,
        "planned_steps": config.steps,
        "status": "complete" if completed == config.steps else "checkpointed",
        "evidence": cases.features.panel.evidence,
        "scope": contract["scope"],
        "elapsed_optimization_seconds": elapsed,
        "trainable_parameters_registered": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "parameters_with_nonzero_last_gradient": sum(
            p.numel()
            for p in model.parameters()
            if p.grad is not None and bool(p.grad.abs().max() > 0)
        ),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "auxiliary_calibration": calibration,
        "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * (1 if sys.platform == "darwin" else 1024),
    }
    if (output / "fit_result.json").exists():
        previous = json.loads((output / "fit_result.json").read_text())
        if previous["checkpoint_sha256"] != result["checkpoint_sha256"]:
            raise ValueError("Completed fit checkpoint changed")
        return previous
    if completed == config.steps:
        result["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "fit_result.json", result, immutable=True)
    return result


def reload_model(
    checkpoint: Path, cases: CaseBook, *, model_factory=None
) -> tuple[ForecastSystem, dict]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    contract = saved["contract"]
    if digest(contract) != saved["contract_hash"] or contract["code_hash"] != source_hash():
        raise ValueError("Replay source/contract differs")
    if cases.transforms.content_hash != contract["transforms_hash"]:
        raise ValueError("Replay fit-only transforms differ")
    initialize(contract["config"]["seed"])
    if "extra_computation" in contract and model_factory is None:
        raise ValueError("This checkpoint requires its registered extra-computation factory")
    model = (
        ForecastSystem(cases.transforms, contract["config"]["arm"])
        if model_factory is None
        else model_factory()
    )
    model.load_state_dict(saved["model"])
    if model.arm == "A4":
        model.fitted_prior_manifest = contract["prior_model"]
    model.eval()
    return model, saved
