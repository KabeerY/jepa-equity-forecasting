"""Independent saved-score review; no fitting, optimizer steps or sealed writes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from behavior_completion.data import source_view
from information_expansion.analysis import calendar_blocks
from information_expansion.controls import read_samples
from information_expansion.dataset import TARGETS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / "artifacts/research/behavior_completion_2026-11-14_v1"
SEEDS = tuple(range(141141, 141146))
CELLS = ("SUP-C", "JEPA-C", "FIXED-C", "SUP-R", "JEPA-R", "FIXED-R")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sensitivity(a, b, blocks, repetitions=10000):
    """Paired seed and common calendar-block resampling, not a new selector.

    Arrays are seed x date. All companies on a date remain together, and the
    same seed/calendar draws are used for both methods. With five seeds this
    is an exploratory robustness calculation, not a confirmatory interval.
    """
    rng = np.random.default_rng(141176)
    time_only, seed_and_time = [], []
    for _ in range(repetitions):
        dates = np.concatenate(
            [blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]
        )
        seeds = rng.integers(len(a), size=len(a))
        aa, bb = a[:, dates], b[:, dates]
        time_only.append(100 * (1 - bb.mean() / aa.mean()))
        seed_and_time.append(100 * (1 - bb[seeds].mean() / aa[seeds].mean()))
    per_seed = 100 * (1 - b.mean(1) / a.mean(1))
    return {
        "mean_loss_reduction_percent": float(100 * (1 - b.mean() / a.mean())),
        "per_paired_seed_percent": dict(zip(map(str, SEEDS), per_seed.tolist())),
        "paired_seed_wins": int((per_seed > 0).sum()),
        "calendar_only_percentile95": np.quantile(time_only, [0.025, 0.975]).tolist(),
        "seed_and_calendar_percentile95": np.quantile(
            seed_and_time, [0.025, 0.975]
        ).tolist(),
        "bootstrap_repetitions": repetitions,
        "scope": "Post-hoc uncertainty sensitivity on inspected data; five paired seeds and fixed 60-session calendar blocks, not multiplicity-adjusted or independent confirmation.",
    }


def main():
    view = source_view()
    data = read_samples("broad", "development")
    mask = (view.split[data["asset"]] == "issuer_holdout") & view.canonical[
        data["asset"]
    ]
    truth = data["targets"][mask]
    issue = data["issue"][mask]
    dates = np.unique(issue)
    year = np.asarray([str(view.sessions[t])[:4] for t in dates])
    reported = json.loads((RUN / "evaluation/point_scores.json").read_text())
    losses, scores = {}, {}
    checked = 0
    source_files = [
        RUN / "final_manifest.json",
        RUN / "evaluation/point_scores.json",
        view.path / "development_samples.npz",
    ]
    for head, suffix in (("original", "outputs"), ("repaired", "head_repair")):
        for cell in CELLS:
            rows = []
            for seed in SEEDS:
                parent = f"{cell}_{seed}"
                path = RUN / "parents" / parent / f"development_{suffix}.npz"
                source_files.append(path)
                with np.load(path, allow_pickle=False) as saved:
                    prediction = saved["observable"][mask]
                assert prediction.shape == truth.shape
                error = (prediction - truth) ** 2
                daily = np.asarray(
                    [np.nanmean(error[issue == date], axis=0) for date in dates]
                )
                values = np.nanmean(daily, axis=0)
                for k, target in enumerate(TARGETS):
                    expected = reported[parent][head]["development"]["issuer_holdout"][
                        target
                    ]["mse"]
                    assert abs(values[k] - expected) < 1e-11, (parent, head, target)
                    checked += 1
                rows.append(daily)
            key = f"{head}/{cell}"
            losses[key] = np.stack(rows)
            scores[key] = dict(zip(TARGETS, np.nanmean(rows, axis=(0, 1)).tolist()))

    blocks = calendar_blocks(view.sessions, dates)
    comparisons = {}
    for head in ("original", "repaired"):
        for a, b, target in (
            ("SUP-R", "JEPA-R", "log_risk20"),
            ("FIXED-R", "JEPA-R", "log_risk20"),
            ("SUP-C", "SUP-R", "log_relative_volume20"),
        ):
            k = TARGETS.index(target)
            aa, bb = losses[f"{head}/{a}"][:, :, k], losses[f"{head}/{b}"][:, :, k]
            assert np.isfinite(aa).all() and np.isfinite(bb).all()
            out = sensitivity(aa, bb, blocks)
            out["yearly_percent"] = {
                y: float(100 * (1 - bb[:, year == y].mean() / aa[:, year == y].mean()))
                for y in sorted(set(year))
            }
            comparisons[f"{head}/{a}__vs__{b}/{target}"] = out

    probe = {}
    for cell in CELLS:
        values = []
        for seed in SEEDS:
            path = RUN / "diagnostics" / f"{cell}_{seed}.json"
            source_files.append(path)
            d = json.loads(path.read_text())["selected_teacher_probe"]
            values.append(d["future_log_activity"]["r2_vs_fit_mean"])
        probe[cell] = {
            "activity_packet_decode_r2_mean": float(np.mean(values)),
            "activity_packet_decode_r2_range": [min(values), max(values)],
            "scope": "Decoding an observed future packet, not forecasting it; all dates are inside the representation fit era.",
        }
    result = {
        "status": "saved_score_review_complete",
        "neural_optimizer_updates": 0,
        "financial_refits": 0,
        "new_model_selection": False,
        "score_combinations_recomputed": checked,
        "issuers": len(set(view.ciks[data["asset"][mask]])),
        "rows": int(mask.sum()),
        "issue_dates": len(dates),
        "calendar_blocks": len(blocks),
        "five_seed_mean_mse": scores,
        "comparisons": comparisons,
        "teacher_packet_decoding": probe,
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_files},
        "review_script_sha256": digest(Path(__file__)),
    }
    (HERE / "audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "score_combinations_recomputed": checked,
                "comparisons": comparisons,
                "teacher_packet_decoding": probe,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
