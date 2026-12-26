"""Replay a saved joint financial forecast using only the admitted input prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--asof", required=True)
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int, default=61111)
    parser.add_argument("--lag", type=int, choices=[0, 1], default=1)
    parser.add_argument("--lead", type=int, choices=[0, 1], default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    snapshot = read(run / "source_snapshot_manifest.json")
    if sha(run / "source_snapshot.tar.gz") != snapshot["archive_sha256"]:
        raise ValueError("Frozen source archive changed")
    for row in snapshot["files"]:
        if sha(run / "source_snapshot" / row["file"]) != row["sha256"]:
            raise ValueError("Frozen source member changed")
    sys.path.insert(0, str(run / "source_snapshot/code/modeling"))
    from worldline_models.response_v2.classical import classical_forecast
    from worldline_models.response_v2.experiment import initialize, reload_model
    from worldline_models.response_v2.forecasts import make_receipts, neural_forecast
    from worldline_models.response_v2.market_run import load_history_inputs
    from worldline_models.response_v2.schema import digest
    from worldline_models.response_v2.training import source_hash

    initialize(args.seed)
    if source_hash() != snapshot["code_hash"]:
        raise ValueError("Replay computation differs")
    directory = run / f"lag{args.lag}"
    cases = load_history_inputs(directory, args.asof)
    protocol = read(directory / "protocol.json")
    if args.asof <= protocol["fit_through"]:
        raise ValueError("Forecast issue must follow fitting")
    symbol = args.symbol.upper()
    if symbol == "GHC":
        symbol = "WPO"
    symbols = [
        row["symbol"]
        for row in read(directory / "data_gate.json")["stocks"]["input_rows"]
    ]
    if symbol not in symbols:
        raise ValueError("Symbol outside the frozen original-security cohort")
    n = symbols.index(symbol)
    origin = cases.features.panel.sessions.index(args.asof)
    issue = origin - args.lead
    if issue < 0 or not cases.present(issue)[n]:
        raise ValueError("Unsupported input or original security already exited")
    arm = args.arm or read(run / "selection.json")["by_lag"][str(args.lag)]["selected"]
    if arm in protocol["arms"]:
        fitted = directory / arm / f"seed_{args.seed}"
        if (
            sha(fitted / "last.pt")
            != read(fitted / "fit_result.json")["checkpoint_sha256"]
        ):
            raise ValueError("Saved checkpoint changed")
        model, saved = reload_model(fitted / "last.pt", cases)
        if (
            saved["contract"]["data"]
            != read(directory / "history_inputs_manifest.json")["data_contract"]
        ):
            raise ValueError(
                "Checkpoint and serving inputs belong to different data contracts"
            )
        forecast = neural_forecast(
            model,
            cases,
            origin,
            read(directory / "inputs/correlations.json"),
            model_hash=saved["contract_hash"],
            lead=args.lead,
        )
    elif arm in protocol["baselines"]:
        model = read(directory / "classical/model.json")
        if (
            digest({k: v for k, v in model.items() if k != "model_hash"})
            != model["model_hash"]
        ):
            raise ValueError("Classical model changed")
        forecast = classical_forecast(model, arm, cases, origin, lead=args.lead)
    else:
        raise ValueError("Unregistered arm")
    destination = (
        args.output
        or run / "replays" / f"lag{args.lag}_{arm}_{symbol}_{args.asof}_lead{args.lead}"
    )
    receipts = make_receipts(
        cases, forecast, destination, security_id=cases.asset_ids[n]
    )
    print(
        json.dumps(
            {
                "status": "historical_replay",
                "symbol": symbol,
                "asof": args.asof,
                "arm": arm,
                "source_lag": args.lag,
                "lead": args.lead,
                "input_prefix_end": cases.features.panel.sessions[-1],
                "scenarios_shared_across_companies": True,
                "optimizer_or_label_store_loaded": False,
                "receipts": receipts,
                "output": str(destination),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
