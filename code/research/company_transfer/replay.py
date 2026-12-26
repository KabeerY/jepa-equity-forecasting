"""Replay a saved accounting prediction without opening any outcome store."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .baselines import add_fcf
from .common import CONFIG, RUN, read, save, sha
from .learning import load_encoder, ridge_predict, setup
from .model import Downstream


def one(model_name, case):
    setup(151185)
    folder = RUN / "input_only_replay" / model_name
    entry = next(x for x in read(folder / "manifest.json") if x["role"] == case)
    path = folder / entry["file"]
    assert sha(path) == entry["sha256"]
    with np.load(path) as data:
        assert not any(k in data for k in ("target", "future", "q", "returns", "response"))
        h = {k.removeprefix("history_"): torch.from_numpy(data[k].copy()) for k in data.files if k.startswith("history_")}
        business, baseline = data["business_context"].copy(), data["baseline"].copy()
        expected_fine, expected_frozen = data["expected_fine"].copy(), data["expected_frozen"].copy()
    checkpoint = torch.load(RUN / "transfer" / model_name / "selected.pt", map_location="cpu", weights_only=False)
    normal = checkpoint["normal"]
    cfg = read(CONFIG)
    model = Downstream(cfg["width"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    known = ((business - normal["business_center"]) / np.asarray(normal["business_scale"])).astype(np.float32).clip(-10, 10)
    with torch.inference_mode():
        fine = model.serve(h, torch.from_numpy(known), torch.tensor(baseline, dtype=torch.float32), torch.tensor(normal["target_center"], dtype=torch.float32), torch.tensor(normal["target_scale"], dtype=torch.float32)).numpy()
        fine = add_fcf(fine)
        encoder, _ = load_encoder(checkpoint["arm"], checkpoint["seed"])
        state = encoder(h).numpy()
    fitted = read(RUN / "transfer" / model_name / "frozen_ridge.json")["fit"]
    frozen = add_fcf(ridge_predict(fitted, np.c_[state, business])) + add_fcf(baseline)
    np.testing.assert_allclose(fine, expected_fine, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(frozen, expected_frozen, rtol=2e-6, atol=2e-7)
    return {"model": model_name, "case": case, "issuer": entry["cik"], "issue": entry["issue_date"], "cutoff": entry["cutoff"], "predicted_OCF_assets": float(fine[0, 0]), "predicted_capex_assets": float(fine[0, 1]), "predicted_FCF_assets": float(fine[0, 2]), "maximum_replay_difference": max(float(abs(fine - expected_fine).max()), float(abs(frozen - expected_frozen).max())), "outcome_files_opened": 0, "optimizer_updates": 0}


def verify():
    results = []
    for folder in sorted((RUN / "input_only_replay").iterdir()):
        if not folder.is_dir():
            continue
        for entry in read(folder / "manifest.json"):
            results.append(one(folder.name, entry["role"]))
    receipt = {"cases": len(results), "model_pairs": len(results) * 2, "numerical_predictions": len(results) * 6, "maximum_replay_difference": max(r["maximum_replay_difference"] for r in results), "optimizer_updates": 0, "outcome_files_opened": 0, "results": results}
    save(RUN / "replay_verification.json", receipt)
    print({k: v for k, v in receipt.items() if k != "results"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--case", default="issuer_holdout", choices=["fit", "issuer_holdout"])
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        if not args.model:
            parser.error("--model is required unless --verify")
        print(one(args.model, args.case))
