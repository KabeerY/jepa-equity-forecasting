"""Exhaustive scored rows with the fixed equal-calendar loss under remainder batches."""

from __future__ import annotations

import numpy as np

from .common import RUN, save, sha
from .data import TrainingData

WEIGHTS = np.array([1 / 12, 1 / 12, 1 / 12, 0.25, 0.25, 1 / 12, 1 / 12, 1 / 12])


def build_schedule(data, seed, passes=3):
    dates = np.unique(data.data["issue"])
    rows = {int(t): np.flatnonzero(data.data["issue"] == t) for t in dates}
    assert min(len(v) for v in rows.values()) >= 8
    batches = sum(int(np.ceil(len(v) / 8)) for v in rows.values())
    rng = np.random.default_rng(seed)
    values = {
        k: []
        for k in (
            "issue",
            "pool",
            "n_scored",
            "obs_weights",
            "latent_weight",
            "moment_rate",
            "pass_index",
        )
    }
    for epoch in range(passes):
        work = []
        for issue, members in rows.items():
            shuffled = rng.permutation(members)
            for start in range(0, len(members), 8):
                work.append((issue, shuffled[start : start + 8]))
        rng.shuffle(work)
        for issue, scored in work:
            members = rows[issue]
            remain = members[~np.isin(members, scored)]
            context = rng.choice(
                remain, size=min(32 - len(scored), len(remain)), replace=False
            )
            pool = np.r_[scored, context]
            ids = np.full(32, -1, np.int32)
            ids[: len(pool)] = pool
            norm = (data.valid[members] * WEIGHTS).sum()
            weights = np.zeros((8, 8), np.float32)
            weights[: len(scored)] = (
                (batches / len(dates)) * WEIGHTS / norm * data.valid[scored]
            )
            values["issue"].append(issue)
            values["pool"].append(ids)
            values["n_scored"].append(len(scored))
            values["obs_weights"].append(weights)
            values["latent_weight"].append((batches / len(dates)) / len(members))
            values["moment_rate"].append(
                0.05 * batches / (len(dates) * int(np.ceil(len(members) / 8)))
            )
            values["pass_index"].append(epoch)
    result = {k: np.asarray(v) for k, v in values.items()}
    result["steps_per_pass"] = np.array(batches)
    result["seed"] = np.array(seed)
    return result


def verify_schedule(data, schedule):
    steps = int(schedule["steps_per_pass"])
    n = len(data.ids)
    rng = np.random.default_rng(141149)
    errors = rng.uniform(0, 5, (n, 8))
    expected = []
    for issue in np.unique(data.data["issue"]):
        ids = np.flatnonzero(data.data["issue"] == issue)
        valid = data.valid[ids]
        expected.append((errors[ids] * valid * WEIGHTS).sum() / (valid * WEIGHTS).sum())
    for epoch in range(3):
        take = np.arange(epoch * steps, (epoch + 1) * steps)
        seen = []
        actual = 0.0
        latent = 0.0
        for i in take:
            nscored = int(schedule["n_scored"][i])
            pool = schedule["pool"][i]
            pool = pool[pool >= 0]
            ids = pool[:nscored]
            seen.extend(ids)
            assert len(pool) <= 32 and nscored <= 8
            assert (data.data["issue"][pool] == schedule["issue"][i]).all()
            assert len(set(data.view.ciks[data.data["asset"][pool]])) == len(pool)
            actual += (errors[ids] * schedule["obs_weights"][i, :nscored]).sum() / steps
            latent += nscored * schedule["latent_weight"][i] / steps
        assert np.array_equal(np.sort(seen), np.arange(n)), (
            "Pass must score every fit row exactly once"
        )
        assert abs(actual - np.mean(expected)) < 1e-6
        assert abs(latent - 1) < 1e-6
    return {
        "eligible_rows_per_pass": n,
        "steps_per_pass": steps,
        "total_steps": 3 * steps,
        "passes": 3,
        "equal_date_aggregation_absolute_error": abs(actual - np.mean(expected)),
        "latent_full_pass_weight": latent,
        "remainder_batches_per_pass": int((schedule["n_scored"][:steps] < 8).sum()),
    }


def main():
    data = TrainingData()
    report = {}
    for seed in range(141141, 141146):
        schedule = build_schedule(data, seed)
        result = verify_schedule(data, schedule)
        path = RUN / "schedules" / f"{seed}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **schedule)
        report[str(seed)] = {**result, "sha256": sha(path)}
        print({"schedule": seed, **result}, flush=True)
    save(RUN / "schedule_verification.json", report)


if __name__ == "__main__":
    main()
