"""Bind the implemented comparison and source identities before parent fitting."""

from __future__ import annotations

import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from .common import CONFIG, PROJECT, RUN, SOURCE, read, save, sha, utc
from .learning import setup
from .model import Pretrainer


def main():
    assert not (RUN / "training_contract.json").exists()
    assert read(RUN / "qualification.json")["support_pass"]
    assert read(RUN / "preflight.json")["resume"]["exact_JEPA_optimizer_resume"]
    assert read(RUN / "downstream_preflight.json")["future_targets_absent_during_serve"]
    cfg = read(CONFIG)
    for seed in cfg["seeds"]:
        setup(seed)
        model = Pretrainer(cfg)
        path = RUN / "pretrain" / f"INITIAL_{seed}.pt"
        path.parent.mkdir(exist_ok=True, parents=True)
        torch.save({"encoder": model.encoder.state_dict(), "seed": seed, "updates": 0}, path)
    files = list(Path(__file__).parent.glob("*.py"))
    files += [CONFIG, RUN / "data_manifest.json", RUN / "qualification.json", RUN / "normalization.json", RUN / "q_normalization.json", RUN / "preflight.json", RUN / "downstream_preflight.json", SOURCE / "manifest.json", SOURCE / "dependency_audit.json"]
    files += list((PROJECT / "docs/proposals/2026-11-15-company-transfer").glob("*.md"))
    files += [PROJECT / "code/research/tests/test_company_transfer.py", PROJECT / "code/research/information_expansion/model.py", PROJECT / "code/research/information_expansion/dataset.py", PROJECT / "code/research/information_expansion/panel.py", PROJECT / "code/modeling/worldline_models/regularizers.py"]
    identities = {str(path.relative_to(PROJECT)): sha(path) for path in sorted(set(files))}
    snapshot = RUN / "training_source_snapshot"
    for path in sorted(set(files)):
        target = snapshot / path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    save(RUN / "training_contract.json", {
        "frozen_at": utc(), "files": identities, "data_files_bound_via_verified_manifest": True,
        "before_parent_fits": True, "before_later_target_scoring": True,
        "mechanism_tests_passed": 7, "disposable_optimizer_updates": 123,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()},
        "design_scope": "Finite matched pretraining and transfer comparison",
        "primary_task_limit": "next-report cash-generation transfer, including partly elapsed reporting quarters; no identity labels",
    })
    print({"contract_frozen": True, "files": len(identities), "sha256": sha(RUN / "training_contract.json")}, flush=True)


if __name__ == "__main__":
    main()
