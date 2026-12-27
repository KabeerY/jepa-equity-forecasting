"""One bounded CPU baseline worker, after the F1 view receipt exists."""

from __future__ import annotations

import os
import time

from .classical import fit_controls
from .common import RUN, read, save, setup, utc
from .data import Dataset
from .evaluation import freeze_component


def main():
    setup(161160)
    freeze_component()
    selection = read(RUN / "selections/F1_view.json")
    view = selection["view"]
    start = time.monotonic()
    save(
        RUN / "classical/worker_status.json",
        {
            "at": utc(),
            "pid": os.getpid(),
            "status": "running",
            "view": view,
            "GPU_used": False,
        },
    )
    try:
        payload = fit_controls(Dataset("fit", view), Dataset("select", view))
    except BaseException as exc:
        save(
            RUN / "classical/worker_status.json",
            {
                "at": utc(),
                "pid": os.getpid(),
                "status": "stopped_or_failed",
                "error": str(exc),
                "seconds": time.monotonic() - start,
                "GPU_used": False,
            },
        )
        raise
    save(
        RUN / "classical/worker_status.json",
        {
            "at": utc(),
            "pid": os.getpid(),
            "status": "complete",
            "view": view,
            "validation_candidates": len(payload["records"]),
            "seconds": time.monotonic() - start,
            "GPU_used": False,
        },
    )
    print(
        {
            "classical_worker": "complete",
            "validation_candidates": len(payload["records"]),
            "view": view,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
