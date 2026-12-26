import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest


def runner():
    path = Path(__file__).resolve().parents[3] / "code/run_dashboard.py"
    spec = importlib.util.spec_from_file_location("dashboard_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_npm_command_uses_windows_command_processor_only_when_required():
    module = runner()
    command = ["npm.cmd", "run", "dev"]
    host = subprocess.list2cmdline([os.environ.get("COMSPEC", "cmd.exe")])
    assert module.service_command(command, windows=True) == f'{host} /d /s /c "npm.cmd run dev"'
    assert module.service_command(command, windows=False) == command
    assert module.service_command([sys.executable, "-V"], windows=True) == [sys.executable, "-V"]


def test_owned_service_process_can_be_started_and_stopped(tmp_path):
    module = runner()
    with (tmp_path / "service.log").open("wb") as log:
        process = module.start_service(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path, os.environ.copy(), log,
        )
    try:
        assert process.poll() is None
        module.stop_service(process.pid)
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


@pytest.mark.skipif(os.name != "nt", reason="Native Windows command-script execution")
def test_windows_command_script_handles_paths_and_arguments_with_spaces(tmp_path):
    module = runner()
    folder = tmp_path / "service files"
    folder.mkdir()
    script = folder / "greeting.cmd"
    script.write_text("@echo off\necho %~1\n", encoding="ascii")
    output = tmp_path / "command.log"
    with output.open("wb") as log:
        process = module.start_service([str(script), "hello world"], tmp_path, os.environ.copy(), log)
    try:
        assert process.wait(timeout=10) == 0
        assert output.read_text(encoding="ascii").strip() == "hello world"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
