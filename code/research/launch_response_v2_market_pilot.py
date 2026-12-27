"""Freeze the authorized computation and supervise five independent local workers."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(project, output):
    sys.path.insert(0, str(project / "code/modeling"))
    from worldline_models.response_v2.artifacts import write_json
    from worldline_models.response_v2.training import source_hash

    manifest = output / "source_snapshot_manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if source_hash() != saved["code_hash"]:
            raise ValueError("Current computation differs from the frozen campaign")
        for row in saved["files"]:
            if sha(output / "source_snapshot" / row["file"]) != row["sha256"]:
                raise ValueError("Frozen source member changed")
        if sha(output / "source_snapshot.tar.gz") != saved["archive_sha256"]:
            raise ValueError("Frozen source archive changed")
        return saved
    candidates = set((project / "code/modeling/worldline_models").rglob("*.py"))
    candidates.update((project / "code/modeling/tests/response_v2").glob("*.py"))
    candidates.update((project / "config/modeling/response_v2").glob("*.json"))
    candidates.add(Path(__file__).resolve())
    candidates.update((project / "code/research").glob("*response_v2*market*.py"))
    candidates.add(
        project
        / "docs/proposals/2026-11-11-financial-forecasting/10_SHARED_MARKET_COMPARISON.md"
    )
    files = []
    for path in sorted(candidates):
        rel = path.relative_to(project)
        destination = output / "source_snapshot" / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        files.append({"file": str(rel), "sha256": sha(path)})
    archive = output / "source_snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as file:
        for row in files:
            file.add(output / "source_snapshot" / row["file"], arcname=row["file"])
    payload = {
        "files": files,
        "archive_sha256": sha(archive),
        "code_hash": source_hash(),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                p: importlib.metadata.version(p)
                for p in (
                    "numpy",
                    "pandas",
                    "torch",
                    "scipy",
                    "pyarrow",
                    "exchange-calendars",
                )
            },
        },
    }
    write_json(manifest, payload, immutable=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project, output = args.project.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = freeze(project, output)
    print(
        json.dumps(
            {
                "phase": "frozen",
                "code_hash": frozen["code_hash"],
                "source_archive": frozen["archive_sha256"],
            }
        ),
        flush=True,
    )
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": str(output / "source_snapshot/code/modeling"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    workers = {}
    for task in ("baselines", "D0", "A0", "A1", "A3"):
        log = (output / f"worker_{task}.log").open("a")
        command = [
            sys.executable,
            "-u",
            "-m",
            "worldline_models.response_v2.market_run",
            "--project",
            str(project),
            "--output",
            str(output),
            "--task",
            task,
        ]
        process = subprocess.Popen(
            command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        workers[task] = (process, log)
    previous, last_report = None, 0
    while workers:
        states = {}
        for task, (process, log) in list(workers.items()):
            code = process.poll()
            if code is not None:
                log.close()
                del workers[task]
                print(
                    json.dumps({"phase": "worker_exit", "task": task, "code": code}),
                    flush=True,
                )
                if code:
                    # Preserve all independent work and checkpoints. The caller
                    # can correct/review the failure without discarding others.
                    (output / f"worker_{task}_failed.txt").write_text(str(code) + "\n")
            else:
                checkpoints = sorted(
                    (output / "lag1" / task).glob("seed_*/progress.json")
                )
                states[task] = [json.loads(p.read_text()) for p in checkpoints]
        now = time.monotonic()
        encoded = json.dumps(states, sort_keys=True)
        if encoded != previous and now - last_report >= 30:
            print(json.dumps({"phase": "progress", "workers": states}), flush=True)
            previous, last_report = encoded, now
        if workers:
            time.sleep(5)
    failures = list(output.glob("worker_*_failed.txt"))
    if failures:
        raise SystemExit(
            "Worker failure; independent checkpoints retained: "
            + ", ".join(p.name for p in failures)
        )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "worldline_models.response_v2.market_run",
            "--project",
            str(project),
            "--output",
            str(output),
            "--task",
            "summarize",
        ],
        cwd=project,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
