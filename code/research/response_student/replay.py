"""Historical-input-only replay of all selected students and supervised readouts."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from information_expansion.dataset import TARGETS

from .common import CONFIG, RUN, read, save, sha
from .data import Dataset, SHARED
from .fit import load_selected
from .readouts import Heads


def history_only(data, rows):
    return {
        key: torch.as_tensor(
            np.asarray(
                value[
                    data.date_index[rows] if key in SHARED else data.source_rows[rows]
                ]
            ).copy()
        )
        for key, value in data.history.items()
    }


def compute():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(CONFIG)
    datasets = {f: Dataset(f) for f in ("select", "development")}
    cases = []
    maximum = 0.0
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            name = f"{arm}_{seed}"
            model, _ = load_selected(name)
            # Poison this training-only route: successful serving cannot call it.
            model.packet_teacher.forward = lambda *_: (_ for _ in ()).throw(
                AssertionError("Future packet encoder called at issuance")
            )
            folder = RUN / "readouts" / name
            saved = torch.load(
                folder / "replacement_head.pt", map_location="cpu", weights_only=False
            )
            head = Heads(saved["width"], saved["raw"])
            head.load_state_dict(saved["model"])
            head.eval()
            linear = read(folder / "linear_head.json")
            for fold, data in datasets.items():
                rows = np.array(
                    [0, len(data.data["issue"]) // 2, len(data.data["issue"]) - 1]
                )
                h = history_only(data, rows)
                with torch.no_grad():
                    out = model.serve(h)
                    state = out["state"].numpy()
                    forecast = (
                        out["forecast"].numpy() * data.norm["target_scale"]
                        + data.norm["target_center"]
                    )
                    z = np.clip(
                        (state - saved["input_mean"]) / saved["input_scale"], -10, 10
                    ).astype(np.float32)
                    a, b = head(torch.tensor(z), model.queries)
                    repaired = (
                        a.numpy() * data.norm["target_scale"]
                        + data.norm["target_center"]
                    )
                x = np.c_[
                    np.ones(len(rows)),
                    np.clip(
                        (state - linear["input_mean"]) / linear["input_scale"], -10, 10
                    ),
                ]
                linear_prediction = np.empty((len(rows), 8))
                for k, label in enumerate(TARGETS):
                    linear_prediction[:, k] = (
                        x @ linear["heads"][label]["coefficient"]
                    ) * linear["target_scale"][k] + linear["target_mean"][k]
                    if k >= 5:
                        # A dated historical beta bypass, never an outcome.
                        linear_prediction[:, k] += np.nan_to_num(
                            data.data["beta"][rows, k - 5]
                        )
                for kind, prediction in (
                    ("original", forecast),
                    ("replacement", repaired),
                    ("linear", linear_prediction),
                ):
                    with np.load(folder / f"{fold}_{kind}.npz") as archive:
                        expected = archive["forecast"][rows]
                        np.testing.assert_allclose(
                            prediction, expected, atol=1e-5, rtol=1e-5
                        )
                        maximum = max(maximum, float(abs(prediction - expected).max()))
                        if kind == "original":
                            np.testing.assert_allclose(
                                state, archive["state"][rows], atol=1e-5, rtol=1e-5
                            )
                cases.append(
                    {
                        "parent": name,
                        "fold": fold,
                        "rows": rows,
                        "issue": data.data["issue"][rows],
                        "asset": data.data["asset"][rows],
                        "selected_pointer_sha256": sha(
                            RUN / f"parents/{name}/selected.json"
                        ),
                        "replacement_head_sha256": sha(folder / "replacement_head.pt"),
                        "forecast": forecast,
                        "replacement_forecast": repaired,
                        "linear_forecast": linear_prediction,
                        "state": state,
                        "conditional_on_fixed_queries": out["conditional"].numpy(),
                        "replacement_on_fixed_queries": b.numpy(),
                    }
                )
    return {
        "source_sha256": sha(__file__),
        "cases": cases,
        "archived_forecast_max_difference": maximum,
        "future_packet_encoder_poisoned_during_all_serving_calls": True,
        "future_labels_or_realized_drivers_required_for_serving": False,
        "optimizer_updates": 0,
    }


def verify():
    saved, actual = read(RUN / "replay_receipt.json"), compute()
    assert saved["source_sha256"] == actual["source_sha256"]
    assert len(saved["cases"]) == len(actual["cases"]) == 24
    count = 0
    for expected, current in zip(saved["cases"], actual["cases"]):
        for key in (
            "parent",
            "fold",
            "selected_pointer_sha256",
            "replacement_head_sha256",
        ):
            assert expected[key] == current[key]
        for key in (
            "forecast",
            "replacement_forecast",
            "linear_forecast",
            "state",
            "conditional_on_fixed_queries",
            "replacement_on_fixed_queries",
        ):
            np.testing.assert_allclose(
                current[key], expected[key], atol=1e-6, rtol=1e-6
            )
            count += np.asarray(current[key]).size
    return {
        "status": "passed",
        "parents": 12,
        "fold_cases": 24,
        "numeric_values": count,
        "archived_forecast_max_difference": actual["archived_forecast_max_difference"],
        "historical_inputs_only": True,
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
        assert not (RUN / "replay_receipt.json").exists()
        save(RUN / "replay_receipt.json", compute())
    print(json.dumps(verify(), sort_keys=True))
