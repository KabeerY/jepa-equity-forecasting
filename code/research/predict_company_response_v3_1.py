"""Read or independently replay a historical forecast using only its pinned input bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from company_response_v3_1_delivery import InputOnly, restore_controls
from worldline_models.company_response_v3_1.forecast import issue
from worldline_models.company_response_v3_1.model import CompanyModel
from worldline_models.company_response_v3_1.receipts import read_rows
from worldline_models.company_response_v3_1.training import source_identity


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(run, receipt):
    meta = json.loads((run / "inference_model.json").read_text())
    panel = json.loads((receipt / "panel.json").read_text())
    inputs = InputOnly(receipt / "inputs_only")
    if (
        meta["source_hash"] != source_identity()
        or meta["data_hash"] != inputs.version_hash
        or panel["contract"]["model_hash"] != meta["model_hash"]
    ):
        raise ValueError("Frozen source, data or model version differs")
    if sha(receipt / "rows.jsonl") != panel["rows_sha256"]:
        raise ValueError("Issued forecast rows changed")
    if meta["kind"] == "classical":
        parameters = run / meta["parameters"]
        if sha(parameters) != meta["parameters_sha256"]:
            raise ValueError("Classical parameters changed")
        model = restore_controls(inputs.stats, parameters).model(meta["model_arm"])
    else:
        weights = run / meta["weights"]
        if sha(weights) != meta["weights_sha256"]:
            raise ValueError("Neural weights changed")
        model = CompanyModel(inputs.stats, meta["model_arm"])
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        model.price_only = meta["price_only"]
    contract = panel["contract"]
    prediction = issue(
        inputs,
        model,
        inputs.meta["origin"],
        inputs.meta["lead"],
        count=contract["scenario_count"],
        seed=contract["scenario_seed"],
    )
    with np.load(receipt / "samples.npz") as saved:
        np.testing.assert_array_equal(prediction["terminal"], saved["terminal"])
    return {
        "exact_replay": True,
        "model": meta["arm"],
        "panel_id": panel["panel_id"],
        "input_only": True,
        "new_optimizer_updates": 0,
        "actuals_loaded": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path("artifacts/research/company_response_v3_1_2026-11-13_v1"),
    )
    parser.add_argument("--case", choices=["ordinary", "release"], default="ordinary")
    parser.add_argument("--lead", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--symbol",
        default="ALL",
        help="Original cohort key, ALL, or canonical CUSIP ID; no current ticker substitution",
    )
    parser.add_argument("--verify-replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = args.run / "replays" / args.case / f"lead_{args.lead}"
    meta = json.loads((args.run / "inference_model.json").read_text())
    requested = None
    if args.symbol != "ALL":
        if args.symbol in meta["asset_ids"]:
            requested = {args.symbol}
        elif args.symbol in meta["cohort_symbols"]:
            requested = {meta["asset_ids"][meta["cohort_symbols"].index(args.symbol)]}
        else:
            raise SystemExit(
                "Unsupported: outside the qualified original historical cohort"
            )
    if args.verify_replay:
        print(json.dumps(replay(args.run, receipt), sort_keys=True))
    for row in read_rows(receipt, requested):
        print(row, end="")


if __name__ == "__main__":
    main()
