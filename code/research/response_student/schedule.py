"""Exhaustive paired batches with exact equal-date aggregation."""

from __future__ import annotations

import numpy as np

from .common import CONFIG, RUN, read, save
from .data import load_fold


def build(issues, seed, passes=6, size=32):
    dates = np.unique(issues)
    members = {int(t): np.flatnonzero(issues == t) for t in dates}
    per_pass = sum(int(np.ceil(len(v) / size)) for v in members.values())
    rng = np.random.default_rng(seed)
    rows, weights, epochs = [], [], []
    for epoch in range(passes):
        batches = []
        for issue, ids in members.items():
            ids = rng.permutation(ids)
            batches.extend((issue, ids[j : j + size]) for j in range(0, len(ids), size))
        rng.shuffle(batches)
        for issue, ids in batches:
            row = np.full(size, -1, np.int32)
            row[: len(ids)] = ids
            rows.append(row)
            weights.append(per_pass / (len(dates) * len(members[issue])))
            epochs.append(epoch)
    return {
        "rows": np.array(rows),
        "weights": np.array(weights, np.float32),
        "pass": np.array(epochs),
        "steps_per_pass": np.array(per_pass),
    }


def verify(schedule, issues, passes=6):
    per = int(schedule["steps_per_pass"])
    fake = np.random.default_rng(151110).uniform(size=len(issues))
    expected = np.mean([fake[issues == t].mean() for t in np.unique(issues)])
    for epoch in range(passes):
        actual, seen = 0.0, []
        for i in range(epoch * per, (epoch + 1) * per):
            ids = schedule["rows"][i]
            ids = ids[ids >= 0]
            assert len(np.unique(issues[ids])) == 1
            seen.extend(ids)
            actual += (fake[ids] * schedule["weights"][i]).sum() / per
        np.testing.assert_array_equal(np.sort(seen), np.arange(len(issues)))
        assert abs(actual - expected) < 1e-6
    return {
        "rows_per_pass": len(issues),
        "steps_per_pass": per,
        "maximum_passes": passes,
        "equal_date_error": abs(actual - expected),
    }


def main():
    cfg = read(CONFIG)
    issues = load_fold("fit")["issue"]
    folder = RUN / "schedules"
    folder.mkdir(exist_ok=True)
    report = {}
    for seed in cfg["seeds"]:
        schedule = build(issues, seed, cfg["maximum_passes"], cfg["batch_size"])
        report[str(seed)] = verify(schedule, issues, cfg["maximum_passes"])
        np.savez_compressed(folder / f"{seed}.npz", **schedule)
    save(RUN / "schedule_verification.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
