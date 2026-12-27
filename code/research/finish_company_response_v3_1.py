"""Finish the current local experiment after all paired models have been scored."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from company_response_v3_1_delivery import restore_controls
from worldline_models.company_response_v3_1.baselines import ARMS
from worldline_models.company_response_v3_1.campaign import load_model
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.detector import constructed
from worldline_models.company_response_v3_1.evaluation import evaluate
from worldline_models.company_response_v3_1.training import save_json, source_identity


def main():
    project = Path(__file__).resolve().parents[2]
    run = project / "artifacts/research/company_response_v3_1_2026-11-13_v1"

    def phase(name):
        save_json(run / "finalization_status.json", {"phase": name})
        print(json.dumps({"phase": name}), flush=True)

    phase("waiting_for_all_30_paired_models_and_scores")
    while not (run / "results.json").exists():
        time.sleep(2)
    result = json.loads((run / "results.json").read_text())
    assert sum(v["parents"] for k, v in result["models"].items() if k not in ARMS) == 30
    assert result["source_hash"] == source_identity()
    while True:
        p = json.loads((run / "processes.json").read_text())
        if not p["active"] and p["pending"] == 0:
            break
        time.sleep(2)
    phase("remaining_no_training_conditional_and_dependence_controls")
    subprocess.run(
        [sys.executable, "-B", "code/research/company_response_v3_1_diagnostics.py"],
        cwd=project,
        check=True,
    )
    torch.set_num_threads(1)
    data = CompanyData(project, run / "inputs_final")
    phase("selected_neural_readout_and_double_monte_carlo")
    best = min(
        (a for a in result["models"] if a not in ARMS),
        key=lambda a: result["models"][a]["validation_F"],
    )
    if not (run / "falsifiers" / f"{best}.json").exists():
        model, sha = load_model(data, run / "fits" / best / "seed_61111")
        f = constructed(model, data.stats, seed=61115201)
        f.update(
            {
                "model_sha256": sha,
                "source_hash": source_identity(),
                "selected_neural_by_validation": True,
            }
        )
        save_json(run / "falsifiers" / f"{best}.json", f)
    controls = restore_controls(data.stats, run / "classical_parameters.npz")
    for group in dict.fromkeys((result["selected_by_validation"], "K", "EMA")):
        output = run / "monte_carlo" / group / "score512.npz"
        if output.exists():
            continue
        if group in ARMS:
            model, identity = controls.model(group), "fit-only classical control"
        else:
            model, identity = load_model(data, run / "fits" / group / "seed_61111")
        evaluate(
            data,
            model,
            controls,
            data.stages["score"],
            output,
            count=512,
            identity=identity,
        )
    for name, script in (
        ("input_only_delivery", "company_response_v3_1_delivery.py"),
        ("independent_final_audit", "audit_company_response_v3_1.py"),
        ("model_card_and_scientific_report", "report_company_response_v3_1.py"),
    ):
        phase(name)
        command = [sys.executable, "-B", "code/research/" + script]
        if name == "input_only_delivery":
            command.append("deliver")
        subprocess.run(command, cwd=project, check=True)
    phase("complete_pending_root_visual_and_readout_review")


if __name__ == "__main__":
    main()
