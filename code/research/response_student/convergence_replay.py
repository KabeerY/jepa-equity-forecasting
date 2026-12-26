"""Read-only input-only replay of the final converged supervised readouts."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .common import CONFIG, RUN, read, save, sha
from .data import Dataset
from .fit import load_selected
from .readouts import Heads
from .replay import history_only


def compute():
    torch.set_num_threads(1)
    cfg = read(CONFIG)
    cases = []
    names = [f"{arm}_{seed}" for seed in cfg["seeds"] for arm in cfg["arms"]] + [
        f"RAW_{seed}" for seed in cfg["seeds"]
    ]
    for name in names:
        model = None if name.startswith("RAW_") else load_selected(name)[0]
        folder = RUN / "head_convergence" / name
        checkpoint = torch.load(
            folder / "selected.pt", map_location="cpu", weights_only=False
        )
        head = Heads(checkpoint["width"], checkpoint["raw"])
        head.load_state_dict(checkpoint["model"])
        head.eval()
        for fold in ("select", "development"):
            data = Dataset(fold)
            rows = np.array(
                [0, len(data.data["issue"]) // 2, len(data.data["issue"]) - 1]
            )
            with torch.no_grad():
                state = (
                    np.asarray(data.data["R"][rows])
                    if model is None
                    else model.serve(history_only(data, rows))["state"].numpy()
                )
                normalized = np.clip(
                    (state - checkpoint["input_mean"]) / checkpoint["input_scale"],
                    -10,
                    10,
                ).astype(np.float32)
                forecast, scenario = head(
                    torch.tensor(normalized),
                    torch.tensor(np.load(RUN / "teacher/queries.npy")),
                )
                forecast = (
                    forecast.numpy() * data.norm["target_scale"]
                    + data.norm["target_center"]
                )
            with np.load(folder / f"{fold}_predictions.npz") as z:
                np.testing.assert_allclose(
                    forecast, z["forecast"][rows], atol=1e-5, rtol=1e-5
                )
            cases.append(
                {
                    "parent": name,
                    "fold": fold,
                    "rows": rows,
                    "forecast": forecast,
                    "fixed_query_prediction": scenario.numpy(),
                    "checkpoint_sha256": sha(folder / "selected.pt"),
                }
            )
    return {
        "cases": cases,
        "source_sha256": sha(__file__),
        "optimizer_updates": 0,
        "future_measurements_used": False,
    }


def verify():
    expected, actual = read(RUN / "convergence_replay.json"), compute()
    assert expected["source_sha256"] == actual["source_sha256"]
    assert len(actual["cases"]) == len(expected["cases"]) == 30
    for a, b in zip(actual["cases"], expected["cases"]):
        for key in ("parent", "fold", "checkpoint_sha256"):
            assert a[key] == b[key]
        for key in ("forecast", "fixed_query_prediction"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-6, rtol=1e-6)
    return {
        "status": "passed",
        "heads": 15,
        "fold_cases": 30,
        "forecast_values": 720,
        "fixed_query_values": 11520,
        "future_measurements_used": False,
        "optimizer_updates": 0,
        "writes_to_run": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.record:
        assert not (RUN / "convergence_replay.json").exists()
        save(RUN / "convergence_replay.json", compute())
    print(json.dumps(verify(), sort_keys=True))
