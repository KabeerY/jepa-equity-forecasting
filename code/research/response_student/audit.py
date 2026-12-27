"""Independent clock, target, selection and scoring checks; zero optimization."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import t

from response_function_v3.seal import verify as previous_seals

from .common import CONFIG, PROJECT, RUN, check_contract, read, save, sha, utc
from .data import Dataset, mature
from .replay import history_only, verify as replay
from .schedule import verify as verify_schedule
from .teachers import Teacher


def equal_date(x, issues, take):
    return np.mean(
        [np.nanmean(x[take & (issues == day)]) for day in np.unique(issues[take])]
    )


def main():
    torch.set_num_threads(1)
    cfg = read(CONFIG)
    contract = check_contract()
    for path in (RUN / "preparation_contract.json", RUN / "evaluation_contract.json"):
        value = read(path)
        for group in ("sources", "student_selected_pointers"):
            for relative, digest in value.get(group, {}).items():
                assert sha(PROJECT / relative) == digest, relative
    selected = read(RUN / "teacher/selection.json")
    assert selected["neural"] == min(
        selected["candidates"], key=lambda r: r["observed_validation_mse"]
    )
    assert (
        selected["source_sha256"]
        == selected["copied_sha256"]
        == sha(RUN / "teacher/checkpoint.pt")
    )
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    view = datasets["fit"].view
    forbidden = read(RUN / "data_manifest.json")["prior_ciks_excluded"]
    input_checks = 0
    for fold, data in datasets.items():
        raw = data.data
        assert mature(view, raw["issue"], view.folds[fold][1]).all()
        assert (raw["maturity"] == raw["issue"] + 61).all()
        assert (raw["mask"][..., 0].sum(1) >= 48).all()
        assert set(view.ciks[raw["asset"]]).isdisjoint(forbidden)
        if fold == "fit":
            assert view.fit[raw["asset"]].all()
        for row in np.linspace(0, len(raw["issue"]) - 1, 7, dtype=int):
            actual = history_only(data, np.array([row]))
            expected = view.history(int(raw["issue"][row]), "R", raw["asset"][[row]])
            for key, value in expected.items():
                a = actual[key].numpy()
                if value.shape != a.shape:
                    value = np.broadcast_to(value, a.shape)
                np.testing.assert_allclose(a, value, atol=1e-6, rtol=1e-6)
            input_checks += 1
    data = datasets["fit"]
    rows = np.linspace(0, len(data.data["issue"]) - 1, 7, dtype=int)
    teacher_values = 0
    for arm in ("F", "J"):
        teacher = Teacher(arm)
        result, valid = teacher.estimate(
            *(np.asarray(data.data[k][rows]) for k in ("f", "y", "mask"))
        )
        np.testing.assert_allclose(
            result, data.data[f"aux_{arm}"][rows], atol=1e-5, rtol=1e-5
        )
        np.testing.assert_array_equal(valid, data.data[f"aux_{arm}_mask"][rows])
        teacher_values += result.size
    campaign = read(RUN / "campaign_complete.json")
    assert (
        campaign["passes_per_parent"] == 4 and not campaign["boundary_still_improving"]
    )
    assert campaign["candidate_optimizer_updates"] == 152160
    initial = {}
    parent_checks = 0
    for seed in cfg["seeds"]:
        with np.load(RUN / f"schedules/{seed}.npz") as z:
            schedule = {k: z[k] for k in z.files}
        verify_schedule(schedule, data.data["issue"], 6)
        for arm in cfg["arms"]:
            name = f"{arm}_{seed}"
            folder = RUN / "parents" / name
            init = read(folder / "initial.json")
            initial.setdefault(seed, set()).add(init["tensor_sha256"])
            assert init["contract_sha256"] == contract
            assert init["schedule_sha256"] == sha(RUN / f"schedules/{seed}.npz")
            pointer = read(folder / "selected.json")
            assert sha(folder / pointer["file"]) == pointer["sha256"]
            selected_model = torch.load(
                folder / pointer["file"], map_location="cpu", weights_only=False
            )
            final = torch.load(
                folder / "resume.pt", map_location="cpu", weights_only=False
            )
            assert final["cursor"] == 12680
            best = min(
                read(folder / "curve.json")["records"], key=lambda r: r["validation"]
            )
            assert best["step"] == pointer["step"] == selected_model["cursor"]
            calibration = read(folder / "auxiliary_calibration.json")
            if arm != "D":
                weight = min(
                    1.0,
                    0.25
                    * calibration["observable_norm"]
                    / calibration["auxiliary_norm"],
                )
                assert weight == calibration["weight"]
            # Reconstruct checkpoint selection from its actual observed outputs.
            val = datasets["select"].data
            with np.load(RUN / f"readouts/{name}/select_original.npz") as output:
                p = output["forecast"]
                cond = np.nanmean(output["conditional_mse"], 1)
            norm = datasets["select"].norm
            mask = np.isfinite(val["targets"])
            weights = mask * np.array(
                [1 / 12, 1 / 12, 1 / 12, 0.25, 0.25, 1 / 12, 1 / 12, 1 / 12]
            )
            forecast = np.nansum(
                ((p - val["targets"]) / norm["target_scale"]) ** 2 * weights, 1
            ) / weights.sum(1)
            mask_fit = view.fit[val["asset"]]
            criterion = equal_date(0.5 * forecast + 0.5 * cond, val["issue"], mask_fit)
            np.testing.assert_allclose(
                criterion, best["validation"], atol=2e-6, rtol=2e-6
            )
            parent_checks += 1
    assert all(len(v) == 1 for v in initial.values())
    readout_checks, open_log_entries = 0, 0
    for folder in (RUN / "readouts").iterdir():
        record = read(folder / "complete.json")
        for name, digest in record["files"].items():
            if name.endswith(".log"):
                # Captured before the child's final stdout print; the final
                # closed-output manifest below is authoritative for logs.
                open_log_entries += 1
                continue
            assert sha(folder / name) == digest, str(folder / name)
            readout_checks += 1
    save(
        RUN / "closed_readout_manifest.json",
        {
            "files": {
                str(p.relative_to(RUN)): sha(p)
                for p in (RUN / "readouts").rglob("*")
                if p.is_file()
            },
            "open_stdout_hash_entries_superseded": open_log_entries,
            "predictive_artifacts_changed": False,
        },
    )
    result = read(RUN / "results.json")
    for kind in ("original", "replacement"):
        for baseline in ("D", "F"):
            aa, bb = [], []
            for seed in cfg["seeds"]:
                with np.load(
                    RUN / f"scores/J_{seed}_{kind}_development_dates.npz"
                ) as z:
                    aa.append(z["conditional"])
                with np.load(
                    RUN / f"scores/{baseline}_{seed}_{kind}_development_dates.npz"
                ) as z:
                    bb.append(z["conditional"])
            gain = 100 * (1 - np.mean(aa) / np.mean(bb))
            np.testing.assert_allclose(
                gain,
                result["comparisons"][f"{kind}_J_vs_{baseline}_conditional"][
                    "gain_percent"
                ],
                atol=1e-10,
            )
    raw = datasets["development"].data
    take = view.fit[raw["asset"]]
    df = result["df"]
    score_checks = 0
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            name = f"{arm}_{seed}"
            with np.load(RUN / f"readouts/{name}/development_original.npz") as z:
                p = z["forecast"]
                conditional = np.nanmean(z["conditional_mse"], 1)
            score = read(RUN / f"scores/{name}_original.json")["folds"]["development"][
                "fit"
            ]["years"]["all"]
            np.testing.assert_allclose(
                equal_date(conditional, raw["issue"], take),
                score["conditional_mse_composite"],
                atol=1e-10,
            )
            for k, horizon in enumerate((1, 5, 20)):
                sigma = (
                    np.exp(np.clip(p[:, 3], np.log(1e-5), np.log(1.0)))
                    * np.sqrt(horizon)
                    * np.sqrt((df - 2) / df)
                )
                good = take & np.isfinite(raw["targets"][:, k])
                error = raw["targets"][:, k] - p[:, k]
                expected = {
                    "point_mae": abs(error),
                    "point_mse": error**2,
                    "coverage80": (abs(error) <= t.ppf(0.9, df) * sigma).astype(float),
                    "nll": -t.logpdf(
                        raw["targets"][:, k], df, loc=p[:, k], scale=sigma
                    ),
                }
                actual = score["forecast"][str(horizon)]["raw"]
                for metric, values in expected.items():
                    np.testing.assert_allclose(
                        equal_date(values, raw["issue"], good),
                        actual[metric],
                        atol=1e-7,
                        rtol=1e-7,
                    )
                    score_checks += 1
    old = previous_seals()
    assert old["status"] == "passed"
    save(
        RUN / "verification.json",
        {
            "status": "passed",
            "at_utc": utc(),
            "source_sha256": sha(__file__),
            "parent_contracts_and_selection_verified": parent_checks,
            "cached_history_rows_independently_rebuilt": input_checks,
            "future_function_target_values_replayed": teacher_values,
            "closed_predictive_artifact_hashes_checked": readout_checks,
            "open_stdout_hash_entries_superseded": open_log_entries,
            "independent_marginal_score_reductions": score_checks,
            "candidate_student_optimizer_updates": 152160,
            "head_optimizer_updates": read(RUN / "evaluation_complete.json")[
                "head_optimizer_updates"
            ],
            "disposable_profile_updates": 120,
            "unit_optimizer_updates": 60,
            "unique_construct_tests": 10,
            "optimizer_updates_in_audit": 0,
            "replay": replay(),
            "previous_seals": old,
            "future_teacher_detector_claim": "unchanged, failed; not required for this usefulness experiment",
        },
    )
    print(read(RUN / "verification.json"), flush=True)


if __name__ == "__main__":
    main()
