"""Replay synthetic results without overwriting original outputs; check geometry."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[3]


def main():
    checks = {}
    with tempfile.TemporaryDirectory(prefix="response-function-replay-") as work:
        target = Path(work)
        for name in ("run.py", "bounded.py", "protocol.json", "bounded_protocol.json"):
            shutil.copy2(ROOT / name, target / name)
        env = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for script, output in (
            ("run.py", "results.json"),
            ("bounded.py", "bounded_results.json"),
        ):
            subprocess.run(
                [sys.executable, "-B", str(target / script)],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=90,
            )
            actual = json.loads((target / output).read_text())
            expected = json.loads((ROOT / output).read_text())
            actual.pop("seconds")
            expected.pop("seconds")
            assert actual == expected, output
            checks[output] = "exact replay excluding time"
    rng = np.random.default_rng(151117)
    basis = rng.normal(size=(32, 8))
    a = rng.normal(size=(8, 3))
    b = rng.normal(size=(8, 3))
    transform = rng.normal(size=(8, 8)) + 3 * np.eye(8)
    c = np.linalg.solve(transform, a - b)
    direct = float(np.mean(np.sum((basis @ (a - b)) ** 2, axis=1)))
    changed = basis @ transform
    gram = changed.T @ changed / 32
    quadratic = float(np.trace(c.T @ gram @ c))
    assert abs(direct - quadratic) < 1e-10
    assert not np.isclose(np.sum(c * c), np.sum((a - b) ** 2))
    checks["function_geometry"] = (
        "invariant to invertible basis change; raw coefficient distance is not"
    )
    assert len(json.loads((ROOT / "results.json").read_text())["rows"]) == 60
    assert len(json.loads((ROOT / "bounded_results.json").read_text())["rows"]) == 48
    checks["protocol_scope"] = (
        "108 aggregate rows, all declared worlds and methods retained"
    )
    new_proposal = PROJECT / "docs/proposals/2026-11-15-response-function-research"
    assert new_proposal.exists(), PROJECT
    documents = list(new_proposal.glob("*.md")) + [
        ROOT / "README.md",
        PROJECT / "docs/DECISION_LOG_2026-11-15_RESPONSE_RESEARCH.md",
    ]
    links = 0
    for file in documents:
        for match in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", file.read_text()):
            dest = unquote(match.strip("<>").split("#")[0])
            if not dest or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", dest):
                continue
            path = Path(dest) if dest.startswith("/") else file.parent / dest
            assert path.exists(), (file, dest)
            links += 1
    checks["local_links"] = links
    result = {
        "status": "passed",
        "checks": checks,
        "neural_optimizer_updates": 0,
        "counterfactual_scope": "synthetic constructed worlds only",
        "protocol_sha256": hashlib.sha256(
            (ROOT / "protocol.json").read_bytes()
        ).hexdigest(),
        "geometry_error": abs(direct - quadratic),
    }
    (ROOT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
