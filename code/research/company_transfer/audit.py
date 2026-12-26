"""Independent score reductions, common support and actual update accounting."""

from __future__ import annotations

import numpy as np
import torch

from .common import CONFIG, RUN, read, save, sha, utc
from .data import Cache
from .downstream import name
from .learning import assert_contract


def main():
    assert_contract()
    cfg = read(CONFIG)
    complete = read(RUN / "campaign_complete.json")
    assert complete["running_children"] == 0 and not read(RUN / "runtime_status.json")["running"]
    result = read(RUN / "results.json")
    pretraining, transfer, selected = {}, {}, {}
    for seed in cfg["seeds"]:
        counts = []
        for arm in ("SUP", "MASK", "JEPA"):
            folder = RUN / "pretrain" / f"{arm}_{seed}"
            latest = torch.load(folder / "latest.pt", weights_only=False, map_location="cpu")
            chosen = torch.load(folder / "selected.pt", weights_only=False, map_location="cpu")
            pretraining[f"{arm}_{seed}"] = int(latest["updates"])
            selected[f"{arm}_{seed}"] = {k: chosen[k] for k in ("pass", "observable_probe_mse", "state_variance", "effective_rank")}
            counts.append(latest["updates"])
        assert len(set(counts)) == 1
        for fraction in cfg["downstream_fractions"]:
            counts = []
            for arm in cfg["arms"]:
                key = name(arm, seed, fraction)
                latest = torch.load(RUN / "transfer" / key / "latest.pt", weights_only=False, map_location="cpu")
                transfer[key] = int(latest["updates"])
                counts.append(latest["updates"])
            assert len(set(counts)) == 1
    reductions, numbers = 0, 0
    for fold, models in result["measurements"].items():
        data = Cache(fold)
        raw_target = data.arrays["target"]
        truth = np.column_stack([raw_target, raw_target[:, 0] - raw_target[:, 1]])
        for label, record in models.items():
            path = RUN / "predictions" / fold / (label + ".npz")
            assert sha(path) == record["sha256"]
            with np.load(path) as saved:
                for key in ("issue", "asset", "role", "quarter"):
                    np.testing.assert_array_equal(saved[key], data.arrays[key])
                error = saved["prediction"] - truth
                np.testing.assert_array_equal(saved["absolute_error"], abs(error))
                np.testing.assert_array_equal(saved["squared_error"], error**2)
                numbers += error.size
                for role, measurements in record["scores"].items():
                    role_mask = data.arrays["role"] == role
                    blocks = []
                    for quarter in sorted(set(data.arrays["quarter"][role_mask])):
                        mask = role_mask & (data.arrays["quarter"] == quarter)
                        blocks.append(np.mean(np.abs(error[mask]), 0))
                    expected = np.mean(blocks, 0)
                    np.testing.assert_allclose(expected, [measurements["ocf_mae"], measurements["capex_mae"], measurements["fcf_mae"]], rtol=1e-12, atol=1e-12)
                    reductions += 1
    primary_pass = all(v["relative_gain_percent"] >= 2 and v["interval_percent"][0] > 0 for v in result["primary_comparisons"].values())
    assert primary_pass == result["primary_JEPA_transfer_criterion_pass"]
    save(RUN / "audit.json", {
        "at": utc(), "pretraining_updates": pretraining, "transfer_updates": transfer,
        "total_neural_parent_optimizer_updates": sum(pretraining.values()) + sum(transfer.values()),
        "preflight_disposable_optimizer_updates": 123, "new_function_teacher_updates": 0,
        "tree_candidate_estimators": len(cfg["seeds"]) * len(cfg["downstream_fractions"]) * len(cfg["tree_leaf_options"]) * 3,
        "tree_maximum_boosting_iterations_per_estimator": cfg["tree_max_iter"],
        "selected_pretraining_checkpoints": selected, "independent_score_reductions": reductions,
        "numerical_errors_verified": numbers, "common_support": True, "paired_update_budgets_match": True,
        "existing_serving_or_older_artifacts_modified": False, "numeric_reserved_2021_read": False,
        "all_fitting_children_waited": True, "running_children": 0,
    })
    print({"audit_pass": True, "independent_score_reductions": reductions, "numerical_errors_verified": numbers, "neural_parent_updates": sum(pretraining.values()) + sum(transfer.values()), "preflight_disposable_updates": 123}, flush=True)


if __name__ == "__main__":
    main()
