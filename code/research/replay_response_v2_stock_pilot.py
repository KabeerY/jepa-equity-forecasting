"""Forecast a named historical security from the saved financial pilot.

Loads the frozen computation, fitted parameters and historical inputs only.
It never opens target packets or reruns optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import sys
from datetime import datetime, timezone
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
    parser.add_argument(
        "--arm", choices=["DIRECT", "FIXED", "JEPA", "RIDGE", "EWMA", "NO_CHANGE"]
    )
    parser.add_argument("--seed", type=int, default=61111)
    parser.add_argument("--lag", type=int, choices=[0, 1], default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    frozen = read(run / "source_snapshot_manifest.json")
    if sha(run / "source_snapshot.tar.gz") != frozen["archive_sha256"]:
        raise ValueError("Source archive changed")
    for row in frozen["files"]:
        if sha(run / "source_snapshot" / row["file"]) != row["sha256"]:
            raise ValueError("Frozen source member changed")
    sys.path.insert(0, str(run / "source_snapshot/code/modeling"))
    import numpy as np
    import torch
    from worldline_models.response_v2.artifacts import write_bytes, write_json
    from worldline_models.response_v2.schema import digest
    from worldline_models.response_v2.stock_model import StockModel, stock_draws
    from worldline_models.response_v2.stock_run import baseline_draws
    from worldline_models.response_v2.training import source_hash
    from worldline_models.response_v2.windows import SessionClock

    torch.set_num_threads(1)
    if source_hash() != frozen["code_hash"]:
        raise ValueError("Replay source differs")
    directory = run / ("lag_" + str(args.lag))
    manifest = read(directory / "history_inputs_manifest.json")
    inputs_path = directory / "history_inputs.pkl"
    if sha(inputs_path) != manifest["sha256"]:
        raise ValueError("Replay history changed")
    inputs = pickle.loads(inputs_path.read_bytes())
    if hasattr(inputs, "targets") or hasattr(inputs, "future"):
        raise ValueError("Serving input bundle contains a target store")
    symbol = args.symbol.upper()
    if symbol == "GHC":
        symbol = "WPO"
    if symbol not in inputs.panel.symbols:
        raise ValueError("Security outside the frozen roster")
    if args.asof not in inputs.panel.sessions:
        raise ValueError("As-of session outside saved inputs")
    if args.asof <= inputs.protocol["fit_through"]:
        raise ValueError("Issue must follow model fitting")
    t = inputs.panel.sessions.index(args.asof)
    n = inputs.panel.symbols.index(symbol)
    if not inputs.input_present(t, args.lag)[n]:
        raise ValueError("Unsupported history or original security already exited")
    arm = args.arm or read(run / "selection.json")["selected"]
    if arm in ("DIRECT", "FIXED", "JEPA"):
        fit_directory = directory / arm / ("seed_" + str(args.seed))
        checkpoint = fit_directory / "last.pt"
        fit = read(fit_directory / "fit_result.json")
        if sha(checkpoint) != fit["checkpoint_sha256"]:
            raise ValueError("Model checkpoint changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (
            saved["contract_hash"] != digest(saved["contract"])
            or saved["contract"]["code_hash"] != source_hash()
        ):
            raise ValueError("Model contract/source differs")
        if saved["contract"]["data_hash"] != manifest["data_hash"]:
            raise ValueError("Checkpoint and input ledger differ")
        torch.manual_seed(args.seed)
        model = StockModel(arm)
        model.load_state_dict(saved["model"])
        model.eval()
        draws, _ = stock_draws(model, inputs, t, args.lag)
        model_hash = fit["checkpoint_sha256"]
    else:
        ridge = read(directory / "ridge.json")
        if ridge["hash"] != digest({k: v for k, v in ridge.items() if k != "hash"}):
            raise ValueError("Ridge fitted parameters changed")
        draws = baseline_draws(arm, inputs, t, args.lag, ridge)
        model_hash = (
            ridge["hash"]
            if arm == "RIDGE"
            else digest({"model": arm, "protocol": inputs.protocol})
        )
    # These samples are separate per-horizon marginal laws, not a validated joint path.
    reference = inputs.panel.prices[t, n, 3]
    reference = None if args.lag or not np.isfinite(reference) else float(reference)
    clock = SessionClock()
    receipts = []
    for j, h in enumerate((1, 5, 20)):
        x = draws[n, j]
        lo, median, hi = np.quantile(x, [0.1, 0.5, 0.9])
        receipt = {
            "security_id": inputs.panel.security_ids[n],
            "symbol": symbol,
            "issue_session": args.asof,
            "issue_at": clock.issue(args.asof),
            "horizon": h,
            "target_start": args.asof,
            "target_end": clock.shift(args.asof, h),
            "model": arm,
            "seed": args.seed,
            "input_lag_sessions": args.lag,
            "model_hash": model_hash,
            "data_hash": manifest["data_hash"],
            "median_return": float(median),
            "lower_80": float(lo),
            "upper_80": float(hi),
            "positive_probability": float((x > 0).mean()),
            "reference_price": reference,
            "equivalent_capital": None
            if reference is None
            else {
                "median": float(reference * (1 + median)),
                "lower": float(reference * (1 + lo)),
                "upper": float(reference * (1 + hi)),
                "basis": "capital_per_original_share_excluding_ordinary_dividends",
            },
            "evidence": "retrospective_early_period_financial_pilot",
            "prospectively_issued": False,
            "law": "512 per-horizon marginal draws; no joint or executable-profit claim",
        }
        receipt["receipt_id"] = digest(receipt)
        receipts.append(receipt)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        stream = io.BytesIO()
        np.save(stream, draws[n], allow_pickle=False)
        write_bytes(args.output / "marginal_scenarios.npy", stream.getvalue())
        for receipt in receipts:
            write_json(
                args.output / ("h" + str(receipt["horizon"]) + ".json"),
                receipt,
                immutable=True,
            )
        if not (args.output / "creation.json").exists():
            write_json(
                args.output / "creation.json",
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "historical_issue_is_information_cutoff": True,
                    "prospectively_issued": False,
                },
                immutable=True,
            )
    print(
        json.dumps(
            {
                "status": "retrospective_forecast_replayed",
                "label_store_loaded": False,
                "forecasts": receipts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
