"""Read-only environment and required-asset check; never print credential values."""
from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    print(f"Python: {sys.version.split()[0]} (3.12+ required)")
    if sys.version_info < (3, 12):
        raise SystemExit("Use Python 3.12 or later.")
    node = shutil.which("node")
    print("Node:", subprocess.check_output([node, "--version"], text=True).strip() if node else "not installed (22.13+ required)")
    for package in ("fastapi", "numpy", "pandas", "torch", "pytest"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "missing; run make setup"
        print(f"{package}: {version}")
    release = ROOT / "artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery"
    registry = release / "registry.json"
    print("Saved serving registry:", "installed" if registry.exists() else "not installed; predictions return an explicit unavailable response")
    if registry.exists():
        data = json.loads(registry.read_text())
        print("Saved aliases:", ", ".join(sorted(data["aliases"])))
    for relative in ("data/processed/universe_current.parquet", "data/snapshots/latest.json", "data/processed/display/sp500_weights.json", "code/frontend/node_modules"):
        print(f"{relative}:", "present" if (ROOT / relative).exists() else "absent")
    print("Local .env:", "present (contents private)" if (ROOT / ".env").exists() else "absent; optional source configuration")
    print("Dashboard exports: exports/<type>/<date>/; no browser download is needed.")


if __name__ == "__main__":
    main()
