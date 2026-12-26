from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
RUN = PROJECT / "artifacts/research/worldline_final_2026-11-16_v1"
SOURCE = PROJECT / "artifacts/research/worldline_final_source_2026-11-16_v1"
BASE = PROJECT / "artifacts/research/information_expansion_2026-11-14_v1"
REPAIR = PROJECT / "artifacts/research/broad_source_repair_2026-11-15_v2"
PROPOSAL = PROJECT / "docs/proposals/2026-11-16-finalization"
CONFIG = PROJECT / "config/modeling/worldline_final_2026-11-16_v1.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return (
            str(value.relative_to(PROJECT))
            if value.is_relative_to(PROJECT)
            else str(value)
        )
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temp.replace(path)


def setup(seed):
    import torch

    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def authorize():
    assert not (RUN / "authorization.json").exists()
    files = list(PROPOSAL.glob("*")) + [
        PROJECT / "docs/experiments/E21.md"
    ]
    files = [p for p in files if p.is_file()]
    save(
        RUN / "authorization.json",
        {
            "at_utc": utc(),
            "authorized_phase": "F0-F6 final comparison through architecture selection",
            "study_scope": "Matched forecast architecture, objective, backbone and calibration comparison",
            "proposal_files": {str(p.relative_to(PROJECT)): sha(p) for p in files},
            "maximum_phase1_parents_before_reuse": 48,
            "maximum_diagnostic_configurations": 2,
            "maximum_F5_readout_fits": 30,
            "MPS_workers": 1,
            "phase2_annual_and_serving_refits": "after the declared Phase 1 architecture selection under the declared selection protocol",
            "paid_compute_or_data": False,
            "outreach": False,
            "agents": False,
            "automatic_cloud_upload": False,
            "dashboard_or_academic_packaging": False,
            "reserved_2021_numeric_read": False,
            "old_seals_or_sources_modified": False,
        },
    )
    print(
        {"campaign_authorized": True, "phase2_selection_gate_retained": True},
        flush=True,
    )


if __name__ == "__main__":
    authorize()
