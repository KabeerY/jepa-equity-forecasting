"""Read-only final verification of the new historical model campaign and its receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from company_response_v3_1_delivery import InputOnly, restore_controls
from predict_company_response_v3_1 import replay
from worldline_models.company_response_v3_1.campaign import SEEDS, load_model
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.evaluation import metrics
from worldline_models.company_response_v3_1.forecast import issue
from worldline_models.company_response_v3_1.training import save_json, source_identity
from worldline_models.response_v2.schema import digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    project = Path(__file__).resolve().parents[2]
    run = project / "artifacts/research/company_response_v3_1_2026-11-13_v1"
    torch.set_num_threads(1)
    frozen = json.loads((run / "frozen_dependencies.json").read_text())
    for name, expected in frozen["files"].items():
        assert sha(project / name) == expected, name
    assert frozen["new_code_hash"] == source_identity()
    assert frozen["feature_manifest_sha256"] == sha(run / "inputs_final/manifest.json")
    data = CompanyData(project, run / "inputs_final")
    assert data.stats == data._fit_stats()
    assert data.version_hash == frozen["data_hash"]
    expected = {
        (a, s)
        for a in ("D", "K", "FIXED", "EMA", "MULTI", "K_PRICE_ONLY")
        for s in SEEDS
    }
    parents = list((run / "fits").glob("*/seed_*/fit_result.json"))
    assert {
        (p.parent.parent.name, int(p.parent.name.split("_")[-1])) for p in parents
    } == expected
    checkpoints = []
    for result_file in parents:
        directory = result_file.parent
        result = json.loads(result_file.read_text())
        contract = json.loads((directory / "contract.json").read_text())
        h = contract.pop("contract_hash")
        assert digest(contract) == h
        assert result["contract_hash"] == h and contract["stats"] == data.stats
        assert (
            contract["data_hash"] == data.version_hash
            and contract["code_hash"] == source_identity()
        )
        assert result["status"] == "complete" and result["history_updates"] == 2000
        assert (
            result["packet_updates"] == 2200 and result["teacher_warmup_updates"] == 200
        )
        assert sha(directory / "last.pt") == result["checkpoint_sha256"]
        for name, expected_hash in frozen["files"].items():
            if "/company_response_v3_1/" in name:
                assert (
                    sha(directory / "source_snapshot" / Path(name).name)
                    == expected_hash
                )
        model, _ = load_model(data, directory)
        checkpoints.append(
            {
                "arm": directory.parent.name,
                "seed": contract["seed"],
                "sha256": result["checkpoint_sha256"],
                "history_updates": 2000,
                "packet_updates": 2200,
            }
        )
        del model
    controls = restore_controls(data.stats, run / "classical_parameters.npz")
    # The source repair cannot change a model whose filing values/masks are disabled.
    replication = []
    previous = project / "artifacts/research/company_response_v3_2026-11-13_v1"
    for seed in SEEDS:
        left_path = previous / "fits/K_PRICE_ONLY" / f"seed_{seed}" / "last.pt"
        right_path = run / "fits/K_PRICE_ONLY" / f"seed_{seed}" / "last.pt"
        expected_old = json.loads(left_path.with_name("fit_result.json").read_text())[
            "checkpoint_sha256"
        ]
        assert sha(left_path) == expected_old
        left = torch.load(left_path, map_location="cpu", weights_only=False)["model"]
        right = torch.load(right_path, map_location="cpu", weights_only=False)["model"]
        checked = 0
        for key, value in left.items():
            if key in ("facts_center", "facts_scale"):
                continue
            assert torch.equal(value, right[key]), (seed, key)
            checked += 1
        replication.append(
            {
                "seed": seed,
                "exact_tensors": checked,
                "excluded_unused_buffers": ["facts_center", "facts_scale"],
            }
        )
    files = []
    replays = 0
    common = {}
    for manifest_file in sorted((run / "scores").glob("**/*.json")):
        if manifest_file.stem not in ("select", "calibrate", "score"):
            continue
        meta = json.loads(manifest_file.read_text())
        path = manifest_file.with_suffix(".npz")
        assert sha(path) == meta["score_sha256"]
        assert (
            meta["code_hash"] == source_identity()
            and meta["data_hash"] == data.version_hash
        )
        relative = manifest_file.parent.relative_to(run / "scores")
        group = relative.parts[0]
        if len(relative.parts) == 1:
            model = controls.model(group)
        else:
            model, _ = load_model(data, run / "fits" / group / relative.parts[1])
        with np.load(path) as saved:
            stage = manifest_file.stem
            origins = saved["origins"]
            np.testing.assert_array_equal(origins, data.stages[stage])
            if stage in common:
                np.testing.assert_array_equal(saved["valid"], common[stage])
            else:
                common[stage] = saved["valid"].copy()
            for d in (0, len(origins) - 1):
                t = int(origins[d])
                label = data.labels([t], training=False)
                for lead in (0, 1):
                    forecast = issue(
                        data,
                        model,
                        t,
                        lead,
                        count=meta["scenario_count"],
                        seed=meta["scenario_seed"],
                    )
                    actual = metrics(
                        forecast["terminal"],
                        label["returns"][0],
                        np.asarray(data.stats["metric_scale"]),
                        controls.sign_base,
                    )
                    np.testing.assert_array_equal(actual, saved["values"][d, lead])
                    np.testing.assert_array_equal(
                        label["horizon_valid"][0], saved["valid"][d, lead]
                    )
                    replays += 1
        files.append(
            {"path": str(path.relative_to(run)), "sha256": meta["score_sha256"]}
        )
    assert len(files) == 117
    # Independent split-adjusted quote arithmetic on uncomplicated endpoints.
    rng = np.random.default_rng(61114601)
    checked = 0
    path_checked = 0
    all_origins = np.concatenate(list(data.stages.values()))
    for _ in range(2000):
        t = int(rng.choice(all_origins))
        j = int(rng.integers(len(data.asset_ids)))
        k = int(rng.integers(3))
        horizon = (1, 5, 20)[k]
        if not data.arrays["horizon_valid"][t, j, k]:
            continue
        events = data.stocks.event_dates[j]
        if any(t < e <= t + horizon for e in events):
            continue
        split = np.prod(data.stocks.splits[t + 1 : t + horizon + 1, j])
        expected_return = (
            split * data.stocks.prices[t + horizon, j, 3] / data.stocks.prices[t, j, 3]
            - 1
        )
        np.testing.assert_allclose(
            data.arrays["returns"][t, j, k], expected_return, atol=2e-14, rtol=0
        )
        checked += 1
        if data.arrays["daily_valid"][t, j, :horizon].all():
            expected_path = np.prod(1 + data.arrays["daily"][t, j, :horizon]) - 1
            np.testing.assert_allclose(
                expected_path, expected_return, atol=2e-14, rtol=0
            )
            path_checked += 1
        if checked >= 200:
            break
    assert checked == 200
    receipt_checks = []
    for root in [run] + sorted((run / "neural_examples").iterdir()):
        for name in ("ordinary", "release"):
            for lead in (0, 1):
                directory = root / "replays" / name / f"lead_{lead}"
                result = replay(root, directory)
                inputs = InputOnly(directory / "inputs_only")
                assert not any(
                    k in inputs.history
                    for k in ("daily", "returns", "horizon_valid", "available_at")
                )
                actual = json.loads((directory / "matured_actuals.json").read_text())
                assert actual["issued_rows_sha256"] == sha(directory / "rows.jsonl")
                receipt_checks.append(result)
    assert len(receipt_checks) == 28
    report = {
        "status": "passed",
        "source_hash": source_identity(),
        "data_hash": data.version_hash,
        "full_parents": 30,
        "forecaster_updates": 60000,
        "packet_updates": 66000,
        "checkpoints": checkpoints,
        "score_files": files,
        "score_replays": replays,
        "independent_simple_endpoints": checked,
        "complete_path_crosschecks": path_checked,
        "input_only_panel_replays": receipt_checks,
        "common_support_stages": list(common),
        "price_only_cross_version_replication": replication,
        "reserved_2021_absent": not any(t.startswith("2021") for t in data.sessions),
        "scope": "verifies computation and provenance; not current deployment or economic-change validation",
    }
    save_json(run / "verification.json", report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("checkpoints", "score_files", "input_only_panel_replays")
            }
        )
    )


if __name__ == "__main__":
    main()
