"""No-update reconstruction of gradient drift and fit-only teacher information."""

from __future__ import annotations

import torch

from .common import CONFIG, RUN, read, save, setup, utc
from .data import TrainingData
from .model import MatchedModel, gradient_metrics
from .preflight import teacher_probe
from .train import kind_of, load_checkpoint, load_schedule


def main():
    setup()
    cfg = read(CONFIG)
    data = TrainingData()
    output = {}
    for seed in cfg["seeds"]:
        schedule = load_schedule(seed)
        for cell in cfg["cells"]:
            name = f"{cell}_{seed}"
            path = RUN / "parents" / name
            if not (path / "complete.json").exists():
                continue
            if (RUN / "diagnostics" / f"{name}.json").exists():
                continue
            model = MatchedModel()
            records = []
            for file in sorted((path / "checkpoints").glob("step_*.pt")):
                saved = torch.load(file, map_location="cpu", weights_only=False)
                cursor = int(saved["cursor"])
                if cursor % 1000 and cursor not in (14206, 28412, 42618):
                    continue
                model.load_state_dict(saved["model"])
                model.train()
                step = min(cursor, len(schedule["issue"]) - 1)
                batch = data.batch(schedule, step, cell[-1])
                _, stats = model.loss(batch, kind_of(cell), saved["auxiliary_weight"])
                norms = gradient_metrics(stats, model)
                weight = saved["auxiliary_weight"]
                records.append(
                    {
                        "checkpoint_cursor": cursor,
                        "diagnostic_batch_cursor": step,
                        "weighted_auxiliary_observable_ratio": weight
                        * norms["auxiliary_norm"]
                        / max(norms["observable_norm"], 1e-10),
                        "teacher_within_date_variance": float(
                            stats["teacher_within_date_variance"]
                        ),
                        "pooled_teacher_variance": float(model.target_moments.variance),
                        "pooled_condition_variance": float(
                            model.condition_moments.variance
                        ),
                        **norms,
                    }
                )
                assert all(p.grad is None for p in model.teacher.parameters())
            model.load_state_dict(load_checkpoint(path, "selected.json")["model"])
            probe = teacher_probe(model, data, schedule)
            output[name] = {
                "gradient_trajectory": records,
                "selected_teacher_probe": probe,
                "gradient_diagnostics": "Recomputed from immutable checkpoint at its next fixed scheduled fit batch, no optimizer update. Final uses last batch.",
                "core_activity_columns": "No history data gradient; future response is measured, not presumed learned"
                if cell.endswith("C")
                else "Admitted history activity has data gradients",
            }
            save(RUN / "diagnostics" / f"{name}.json", output[name])
            print(
                {
                    "checkpoint_diagnostics": name,
                    "activity_teacher_r2": probe["future_log_activity"][
                        "r2_vs_fit_mean"
                    ],
                },
                flush=True,
            )
    count = sum(
        (RUN / "diagnostics" / f"{cell}_{seed}.json").exists()
        for seed in cfg["seeds"]
        for cell in cfg["cells"]
    )
    if count == 30:
        save(
            RUN / "diagnostics/complete.json",
            {
                "status": "complete",
                "parents": 30,
                "neural_optimizer_updates": 0,
                "at_utc": utc(),
            },
        )


if __name__ == "__main__":
    main()
