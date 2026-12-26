from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from worldline_models.revision.data import build_data, prepare
from worldline_models.temporal.controls import repair
from worldline_models.temporal.inputs import TemporalInputs
from worldline_models.temporal.network import (
    TemporalModel,
    date_variance_penalty,
    make_teacher,
    training_loss,
    update_teacher,
)
from worldline_models.temporal.training import evaluate, train


@pytest.fixture
def neural_config():
    root = Path(__file__).resolve().parents[3]
    config = json.loads((root / "config/modeling/temporal_revision_v1.json").read_text())
    config.update(
        history_sessions=8,
        patch_sessions=2,
        width=8,
        asset_embedding_width=4,
        epochs=2,
        batch_size=32,
        checkpoint_every_steps=3,
        cpu_threads=1,
        repair_epochs=2,
    )
    return config


def test_temporal_cutoff_and_reencoding_observation_contract(source, neural_config):
    frame, config, sessions = source
    data = build_data(frame, config)
    initial = TemporalInputs(data, neural_config)
    ids = data.split_ids("selection")[:4]
    altered = copy.deepcopy(data)
    # No input normalization may be refitted to evaluation observations or targets.
    altered.targets[ids] *= 100
    altered.values[data.origins[ids] + 1, :8] += 100
    changed = TemporalInputs(altered, neural_config)
    a, b = initial.batch(ids, future=True), changed.batch(ids, future=True)
    torch.testing.assert_close(a["update_row"], b["update_row"])
    np.testing.assert_array_equal(initial.mean, changed.mean)
    assert not a["update_row"][:, :8, 1].any()
    # For one origin, future changes cannot alter initial or revision inputs.
    one = ids[:1]
    changed_data = copy.deepcopy(data)
    changed_data.values[data.origins[one[0]] + 1 :] += 10
    other = TemporalInputs(changed_data, neural_config).batch(one, future=True)
    before = initial.batch(one, future=True)
    torch.testing.assert_close(before["history"], other["history"])
    torch.testing.assert_close(before["update"], other["update"])
    torch.testing.assert_close(before["update_row"], other["update_row"])
    assert not torch.allclose(before["future"], other["future"])


@pytest.mark.parametrize("operator", ["gru", "tcn", "attention"])
@pytest.mark.parametrize("relation", ["pool", "set", "none"])
def test_operators_and_relations_have_finite_jepa_gradients(
    source, neural_config, operator, relation
):
    frame, cfg, _ = source
    neural_config.update(operator=operator, relation=relation)
    bank = TemporalInputs(build_data(frame, cfg), neural_config)
    model = TemporalModel(neural_config)
    teacher = make_teacher(model)
    batch = bank.batch(bank.fit_ids[:8], future=True)
    out = model(batch)
    assert out["state"].shape == (8, 8, 8)
    torch.testing.assert_close(out["initial_mean"], torch.zeros_like(batch["risk"]))
    torch.testing.assert_close(out["initial_sigma"], batch["risk"])
    loss, parts = training_loss(model, teacher, batch, "D", neural_config)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(parts["jepa"])
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert all(p.grad is None for p in teacher.parameters())
    before = next(teacher.parameters()).clone()
    with torch.no_grad():
        next(model.encoder.parameters()).add_(1)
    update_teacher(teacher, model, 0.9)
    torch.testing.assert_close(next(teacher.parameters()), before + 0.1)


def test_initial_forecast_is_invariant_to_context_update(source, neural_config):
    frame, cfg, _ = source
    bank = TemporalInputs(build_data(frame, cfg), neural_config)
    batch = bank.batch(bank.fit_ids[:12])
    model = TemporalModel(neural_config)
    with torch.no_grad():
        model.head.net[-1].weight.normal_()  # Do not let the zero-initialized head hide leakage.
    before = model(batch)
    batch["update"] = torch.randn_like(batch["update"]) * 10
    after = model(batch)
    torch.testing.assert_close(before["initial_mean"], after["initial_mean"])
    assert not torch.allclose(before["revised_mean"], after["revised_mean"])


def test_variance_regularizer_cannot_be_satisfied_by_static_asset_ids():
    identities = torch.randn(1, 8, 16).expand(32, -1, -1)
    random_dates = torch.randn(32, 8, 16)
    assert date_variance_penalty(identities, 0.2) > 0.18
    assert date_variance_penalty(random_dates, 0.2) < 0.01


@pytest.mark.parametrize("stop_step", [3, 6])
def test_resume_is_exact_and_calibration_is_never_scored(
    source, neural_config, tmp_path, stop_step
):
    frame, config, _ = source
    frame.to_parquet(tmp_path / "prices.parquet")
    config["source"] = "prices.parquet"
    config_file = tmp_path / "data_config.json"
    config_file.write_text(json.dumps(config))
    dataset = tmp_path / "data"
    prepare(config_file, tmp_path, dataset)
    uninterrupted, interrupted = tmp_path / "continuous", tmp_path / "resumed"
    done = train(neural_config, dataset, uninterrupted, "D", 88)
    paused = train(neural_config, dataset, interrupted, "D", 88, stop_after_steps=stop_step)
    assert paused["status"] == "checkpointed"
    resumed = train(neural_config, dataset, interrupted, "D", 88, resume=True)
    assert done["best_selection"] == resumed["best_selection"]
    for filename in ("last.pt", "best.pt"):
        a = torch.load(uninterrupted / filename, weights_only=False)
        b = torch.load(interrupted / filename, weights_only=False)
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key], b["model"][key], atol=0, rtol=0)
        if "teacher" in a:
            for key in a["teacher"]:
                torch.testing.assert_close(a["teacher"][key], b["teacher"][key], atol=0, rtol=0)
    result = evaluate(dataset, interrupted, allow_exploratory=True)
    assert result["calibration_scored"] is False
    assert {r["split"] for r in result["scores"]} == {"selection", "diagnostic"}
    for rescue in (False, True):
        repaired = repair(dataset, interrupted, rescue=rescue, allow_exploratory=True)
        assert repaired["parent_encoder_frozen"]
        assert repaired["calibration_scored"] is False
        assert {r["split"] for r in repaired["scores"]} == {"selection", "diagnostic"}
        assert (
            repair(dataset, interrupted, rescue=rescue, allow_exploratory=True, resume=True)[
                "best_sha256"
            ]
            == repaired["best_sha256"]
        )
    assert train(neural_config, dataset, interrupted, "D", 88, resume=True)["status"] == "complete"
    with pytest.raises(FileExistsError):
        train(neural_config, dataset, interrupted, "D", 88)
    changed = dict(neural_config, learning_rate=0.1)
    with pytest.raises(ValueError, match="identity mismatch"):
        train(changed, dataset, interrupted, "D", 88, resume=True)
