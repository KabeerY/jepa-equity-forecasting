"""Fit accounting remains accurate with reused parents and incomplete saves."""

import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def monitor():
    path = Path(__file__).resolve().parents[3] / "code/research/worldline_final/progress.py"
    spec = importlib.util.spec_from_file_location("worldline_progress_monitor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unique_parent_totals_and_current_pass_do_not_double_count_reuse(
    tmp_path, monitor
):
    parents = {}
    for view in ("R", "X"):
        for seed in (161161, 161162, 161163):
            parents[f"SUP_{view}_{seed}"] = {
                "identity": {
                    "view": view,
                    "objective": "SUP",
                    "seed": seed,
                    "spec": {"backbone": "attention"},
                },
                "status": "complete_budget",
                "stages": ["F1", "F2"] if view == "R" else ["F1"],
                "completed_passes": 12,
            }
    parents["FIXED_first"] = {
        "identity": {"view": "R", "objective": "FIXED", "seed": 161161},
        "status": "complete_budget",
    }
    parents["FIXED_current"] = {
        "identity": {
            "view": "R",
            "objective": "FIXED",
            "seed": 161162,
            "spec": {"backbone": "attention"},
        },
        "status": "running",
        "completed_passes": 5,
        "pass_batch_cursor": 1039,
        "requested_passes": 12,
        "fit_rows": 531853,
        "batch_size": 256,
        "optimizer_updates": 11429,
        "pid": 999999,
    }
    (tmp_path / "parent_ledger.json").write_text(
        json.dumps({"parents": parents, "maximum": 48})
    )
    (tmp_path / "stages").mkdir()
    (tmp_path / "stages/F1.json").write_text("{}")
    tree = tmp_path / "classical/trees"
    tree.mkdir(parents=True)
    (tree / "configuration_0_task_0.joblib").write_text("not loaded")
    (tree / "configuration_0_task_1.tmp.joblib").write_text("incomplete; never counted")
    result = monitor.collect(tmp_path, {}, is_alive=lambda _: True)
    assert (
        result["fit_done"],
        result["fit_total"],
        result["fit_left"],
        result["fit_queued"],
    ) == (7, 27, 20, 19)
    assert result["current"]["passes"] == 5.5
    assert result["stages"][0]["done"] == 6 and result["stages"][1]["done"] == 1
    assert result["trees_done"] == 1


def test_reader_keeps_last_good_snapshot_when_a_save_is_incomplete(tmp_path, monitor):
    path = tmp_path / "status.json"
    path.write_text('{"updates":250}')
    reader = monitor.Reader()
    assert reader.get(path)["updates"] == 250
    path.write_text('{"updates":')
    assert reader.get(path)["updates"] == 250
    path.write_text('{"updates":500}')
    assert reader.get(path)["updates"] == 500


@pytest.mark.parametrize("replace_file", [False, True], ids=["rewrite", "replace"])
def test_reader_detects_same_size_change_with_unchanged_file_time(
    tmp_path, monitor, replace_file
):
    path = tmp_path / "status.json"
    path.write_text('{"updates":250}', encoding="utf-8")
    reader = monitor.Reader()
    assert reader.get(path)["updates"] == 250
    original = path.stat()

    target = path.with_suffix(".tmp") if replace_file else path
    target.write_text('{"updates":500}', encoding="utf-8")
    os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
    if replace_file:
        target.replace(path)

    current = path.stat()
    assert (current.st_mtime_ns, current.st_size) == (
        original.st_mtime_ns,
        original.st_size,
    )
    assert reader.get(path)["updates"] == 500


def test_prepared_parallel_cases_are_not_counted_as_canonical_completion(tmp_path, monitor):
    stage = tmp_path / "parallel"
    stage.mkdir()
    (tmp_path / "acceleration_freeze.json").write_text(json.dumps({"stage": str(stage)}))
    (stage / "progress.json").write_text(json.dumps({"completed": 64, "total": 1920, "status": "running"}))
    result = monitor.collect(tmp_path, {}, is_alive=lambda _: False)
    assert result["parallel_change"]["completed"] == 64
    assert result["calibration_done"] == result["stress_done"] == 0
    assert not result["evaluation_complete"]


def test_cloud_controller_completion_closes_monitor_only_after_manifest(tmp_path, monitor):
    (tmp_path / "cloud_controller.log").write_text("{'phase1': 'complete', 'worker_finished': True}\n")
    assert not monitor.collect(tmp_path, {}, is_alive=lambda _: False)["evaluation_complete"]
    (tmp_path / "PHASE1_MANIFEST.json").write_text("{}")
    assert monitor.collect(tmp_path, {}, is_alive=lambda _: False)["evaluation_complete"]


def test_dead_parallel_worker_is_not_displayed_as_running(tmp_path, monitor):
    stage = tmp_path / "parallel"
    stage.mkdir()
    (tmp_path / "acceleration_freeze.json").write_text(json.dumps({"stage": str(stage)}))
    (stage / "launch.json").write_text('{"pid":12345}')
    (stage / "progress.json").write_text('{"completed":64,"total":1920,"status":"running"}')
    result = monitor.collect(tmp_path, {}, is_alive=lambda _: False)
    assert result["parallel_change"]["status"] == "stopped"
    assert not result["evaluation_complete"]
