"""Start or stop JEPA Equity Forecasting without training anything."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "data/runtime/demo"


def service_command(command, *, windows=None):
    windows = os.name == "nt" if windows is None else windows
    if windows and command[0].lower().endswith((".cmd", ".bat")):
        host = subprocess.list2cmdline([os.environ.get("COMSPEC", "cmd.exe")])
        return f'{host} /d /s /c "{subprocess.list2cmdline(command)}"'
    return command


def start_service(command, cwd, env, log):
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen(service_command(command), cwd=cwd, env=env,
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, **options)


def stop_service(pid):
    if os.name == "nt":
        result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        if result.returncode not in (0, 128):
            raise RuntimeError(f"Could not stop owned process {pid}; taskkill exit {result.returncode}")
    else:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def healthy(url):
    try:
        with urlopen(url, timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    pid_path = STATE / "processes.json"
    previous = json.loads(pid_path.read_text(encoding="utf-8")) if pid_path.exists() else {}
    if args.stop:
        for name, record in previous.items():
            if record.get("owned"):
                stop_service(record["pid"])
                print(f"Stopped {name}")
        pid_path.unlink(missing_ok=True)
        return
    python = Path(sys.executable)
    npm = shutil.which("npm")
    if not python.exists() or not npm:
        raise SystemExit("Use the existing project Python environment and a Node.js/npm installation.")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / p) for p in ("code/backend", "code/research", "code/modeling"))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    services = {
        "backend": ([str(python), "-B", "-m", "uvicorn", "worldline_api.app:app", "--host", "127.0.0.1", "--port", "8000"], ROOT, "http://127.0.0.1:8000/api/v1/health"),
        "frontend": ([npm, "run", "dev", "--", "--host", "127.0.0.1"], ROOT / "code/frontend", "http://localhost:3000/"),
    }
    records = {}
    for name, (command, cwd, url) in services.items():
        if healthy(url):
            records[name] = previous.get(name, {"owned": False})
            print(f"{name}: already running")
            continue
        with (STATE / f"{name}.log").open("ab") as log:
            process = start_service(command, cwd, env, log)
        records[name] = {"owned": True, "pid": process.pid}
        pid_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        for _ in range(45):
            if healthy(url):
                break
            if process.poll() is not None:
                raise SystemExit(f"{name} exited; inspect {STATE / (name + '.log')}")
            time.sleep(.4)
        else:
            raise SystemExit(f"{name} did not become ready; inspect its log")
        print(f"{name}: ready")
    pid_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Open http://localhost:3000/ — Predict One or Predict All. No training starts.")


if __name__ == "__main__":
    main()
