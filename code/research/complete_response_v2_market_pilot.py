"""Finish frozen-model scoring with an equivalent faster calendar-bound lookup.

Training source/checkpoints stay immutable. The only replaced reporting helper
hoists two invariant DataFrame reductions out of a 1,236-session comprehension.
Its resampling, RNG, weights, output fields and estimand are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    frozen = json.loads((run / "source_snapshot_manifest.json").read_text())
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha(run / "source_snapshot.tar.gz") == frozen["archive_sha256"]
    for row in frozen["files"]:
        assert sha(run / "source_snapshot" / row["file"]) == row["sha256"]
    sys.path.insert(0, str(run / "source_snapshot/code/modeling"))
    import numpy as np
    import pandas as pd
    from worldline_models.response_v2 import market_run
    from worldline_models.response_v2.artifacts import write_json
    from worldline_models.response_v2.training import source_hash

    assert source_hash() == frozen["code_hash"]
    original = market_run.paired_calendar

    def paired_calendar_fast(left, right, sessions, block, horizon=None, joint=False):
        keys = ["origin", "horizon", "query_id" if joint else "security_id"]

        def values(frame):
            use = frame.supported & frame.stage.eq("score") & frame.lead.eq(0)
            use &= (
                frame.query_split.eq("validation")
                if joint
                else frame.issuer_fold.eq("fit")
            )
            if horizon is not None:
                use &= frame.horizon.eq(horizon)
            return frame.loc[use].groupby(keys).normalized_crps.mean()

        pairs = pd.concat(
            [values(left).rename("a"), values(right).rename("b")], axis=1
        ).dropna()
        if pairs.empty:
            return {"status": "no_common_outcomes"}
        pairs["delta"] = pairs.a - pairs.b
        by_date = (
            pairs.groupby(["origin", "horizon"]).delta.mean().groupby("origin").mean()
        )
        # Same exact bounds as the frozen helper, computed once per comparison.
        first = left.loc[left.stage.eq("score")].origin.min()
        last = left.origin.max()
        days = [d for d in sessions if first <= d <= last]
        x = by_date.reindex(days).to_numpy()
        rng = np.random.default_rng([61112621, block, horizon or 0, int(joint)])
        draws = []
        for _ in range(20):
            starts = rng.integers(0, len(x), (500, int(np.ceil(len(x) / block))))
            indexes = ((starts[..., None] + np.arange(block)) % len(x)).reshape(
                500, -1
            )[:, : len(x)]
            draws.extend(np.nanmean(x[indexes], axis=1).tolist())
        return {
            "status": "exploratory_paired_calendar_block_interval",
            "block": block,
            "horizon": horizon,
            "dates": len(by_date),
            "calendar_dates": len(x),
            "difference_first_minus_second": float(np.nanmean(x)),
            "interval_95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "resamples": 10000,
            "seeds_averaged_before_resampling": True,
            "query_set": "validation_joint" if joint else "fit_issuer_marginals",
        }

    sessions = pd.bdate_range("2017-01-02", periods=150).strftime("%Y-%m-%d").tolist()
    rows = [
        dict(
            origin=day,
            horizon=h,
            security_id=name,
            query_id=name,
            query_split="validation",
            issuer_fold="fit",
            seed=seed,
            lead=0,
            supported=(t % 17 != 0),
            stage="score",
            normalized_crps=0.5 + t * 0.001 + h * 0.0001,
        )
        for t, day in enumerate(sessions)
        for h in (1, 5, 20)
        for name in ("a", "b")
        for seed in (61111, 61112)
    ]
    left = pd.DataFrame(rows)
    right = left.assign(normalized_crps=left.normalized_crps * 1.01)
    checks = []
    for block, horizon, joint in ((60, None, False), (20, 5, False), (120, None, True)):
        assert original(
            left, right, sessions, block, horizon, joint
        ) == paired_calendar_fast(left, right, sessions, block, horizon, joint)
        checks.append(
            {"block": block, "horizon": horizon, "joint": joint, "exact_match": True}
        )
    write_json(
        run / "postprocessing_contract.json",
        {
            "script": str(Path(__file__).relative_to(args.project.resolve())),
            "script_sha256": sha(Path(__file__)),
            "training_code_hash": source_hash(),
            "change": "Hoist invariant score-calendar bounds out of repeated full-table scans",
            "estimand_or_resampling_changed": False,
            "exact_equivalence_checks": checks,
        },
        immutable=True,
    )
    market_run.paired_calendar = paired_calendar_fast
    begin = time.perf_counter()
    result = market_run.summarize(args.project.resolve(), run)
    print(
        json.dumps({**result, "postprocessing_seconds": time.perf_counter() - begin}),
        flush=True,
    )


if __name__ == "__main__":
    main()
