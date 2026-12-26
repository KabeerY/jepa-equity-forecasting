"""Bounded sequential annual work; exits after its finite queue."""
from __future__ import annotations
import subprocess
import sys
import time
from .common import BUILD, read, save, utc


def main():
    first = BUILD / "folds/annual_2024/NEURAL_COMPLETE.json"
    deadline = time.monotonic()+1800
    while not first.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("First annual fit did not finish; no duplicate fit launched")
        time.sleep(5)
    for name in ("annual_2025","annual_2026"):
        if (BUILD / "folds" / name / "NEURAL_COMPLETE.json").exists():
            continue
        save(BUILD / "annual_controller.json",{"stage":"running","fold":name,"at":utc()})
        log_path = BUILD / "folds" / f"{name}.log"
        with log_path.open("a") as log:
            result = subprocess.run([sys.executable,"-B","-m","worldline_final_build.refit",name],
                                    stdout=log,stderr=log,timeout=3600)
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}; see {log_path}")
    save(BUILD / "annual_controller.json",{"stage":"all_three_neural_annual_refits_complete","at":utc()})


if __name__ == "__main__":
    main()
