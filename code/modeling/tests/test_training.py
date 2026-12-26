from __future__ import annotations

import json
from pathlib import Path

from worldline_models import training


def test_screen_resume_uses_selected_full_checkpoint_without_repeating_screen(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = tmp_path / "screen"
    full_output = output / "full_residual_redundancy"
    full_output.mkdir(parents=True)
    latest = full_output / "latest.pt"
    latest.touch()
    (output / "screening_summary.json").write_text(
        json.dumps(
            {
                "status": "winner_selected",
                "winner": "residual_redundancy",
                "candidates": [{"regularizer": "residual_redundancy"}],
            }
        )
    )
    calls: list[dict[str, object]] = []

    def fake_train_experiment(
        config,
        *,
        project_root,
        output_dir,
        resume=None,
    ):
        calls.append(
            {
                "kind": config["regularization"]["kind"],
                "weight": config["regularization"]["weight"],
                "output_dir": Path(output_dir),
                "resume": Path(resume) if resume else None,
            }
        )
        return {"steps": 3000, "output_dir": str(output_dir)}

    monkeypatch.setattr(training, "train_experiment", fake_train_experiment)
    config = {
        "regularization": {"kind": "none", "weight": 0.0},
        "training": {"max_steps": None},
        "screening": {
            "candidates": ["none", "residual_redundancy"],
            "candidate_weights": {"none": 0.0, "residual_redundancy": 1.0},
        },
    }

    result = training.screen_regularizers(
        config,
        project_root=tmp_path,
        output_dir=output,
        full_after_screen=True,
        resume_full_if_available=True,
    )

    assert len(calls) == 1
    assert calls[0]["kind"] == "residual_redundancy"
    assert calls[0]["weight"] == 1.0
    assert calls[0]["resume"] == latest
    assert result["full_run"]["steps"] == 3000
    assert result["resumed_from"] == str(latest)
