"""Critical replacement invariants; financial scores are not asserted here."""

import copy

import torch

from behavior_completion.data import core_history, future_history
from behavior_completion.model import MatchedModel, PooledMoments, update


def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(141151)
    norm = {"future_activity_center": 0.0, "future_activity_scale": 1.0}
    old = {"stock": {"center": [0.0] * 12, "scale": [1.0] * 12}}
    r = torch.randn(4, 126) * 0.01
    h = future_history(r, torch.randn(4, 126), norm, old)
    f = future_history(torch.randn(4, 20) * 0.01, torch.randn(4, 20), norm, old)
    return {
        "history": h,
        "future": f,
        "q": torch.randn(4, 8),
        "valid": torch.ones(4, 8, dtype=torch.bool),
        "groups": torch.tensor([1, 1, 2, 3]),
        "scored": torch.tensor([True, True, True, True]),
        "obs_weights": torch.ones(4, 8) / 32,
        "latent_weights": torch.ones(4) / 4,
        "moment_rate": 0.05,
    }


def test_between_date_common_signal_has_nonzero_correct_pooled_variance():
    m = PooledMoments()
    expected_mean = torch.zeros(64)
    expected_second = torch.ones(())
    for step in range(400):
        value = torch.full((32, 64), float((-1) ** step))
        m.update(value, 0.05)
        expected_mean = 0.95 * expected_mean + 0.05 * value.mean(0)
        expected_second = 0.95 * expected_second + 0.05 * value.square().mean()
    torch.testing.assert_close(
        m.variance, expected_second - expected_mean.square().mean()
    )
    assert float(m.variance) > 0.99


def test_own_lineage_future_mutation_does_not_change_own_condition():
    batch = fixture()
    model = MatchedModel()
    _, a = model.loss(batch, "jepa", 0.2)
    shifted = copy.deepcopy(batch)
    shifted["future"]["stock"][:2, :, 8] += 3
    _, b = model.loss(shifted, "jepa", 0.2)
    torch.testing.assert_close(
        a["future_conditions"][:2], b["future_conditions"][:2], atol=0, rtol=0
    )
    assert not torch.equal(a["future_targets"][:2], b["future_targets"][:2])


def test_future_activity_changes_teacher_at_fixed_returns_including_core_history():
    batch = fixture()
    for core in (False, True):
        b = copy.deepcopy(batch)
        if core:
            b["history"]["stock"][..., 8:] = 0
            b["history"]["stock_mask"][..., 8:] = False
        model = MatchedModel()
        _, before = model.loss(b, "jepa", 0.2)
        b["future"]["stock"][..., 8] += 1
        _, after = model.loss(b, "jepa", 0.2)
        assert (before["future_targets"] - after["future_targets"]).abs().max() > 1e-5


def test_missing_activity_keeps_return_targets_and_teacher_return_mask():
    batch = fixture()
    batch["future"]["stock"][..., 8] = 0
    batch["future"]["stock_mask"][..., 8] = False
    batch["valid"][:, 4] = False
    model = MatchedModel()
    value, stats = model.loss(batch, "jepa", 0.2)
    assert torch.isfinite(value)
    assert batch["future"]["stock_mask"][..., 0].all()
    assert torch.isfinite(stats["future_targets"]).all()


def test_gradient_absence_core_activity_columns_and_serve_after_real_update():
    batch = fixture()
    batch["groups"] = torch.arange(4)
    # The exact history masking used for the actual core batches.
    numpy_history = {k: v.numpy() for k, v in batch["history"].items()}
    batch["history"] = {
        k: torch.as_tensor(v) for k, v in core_history(numpy_history).items()
    }
    batch["future"]["stock"].requires_grad_(True)
    model = MatchedModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    weight, _ = update(model, optimizer, batch, "jepa", 0.2, 21)
    assert weight == 0.2
    assert batch["future"]["stock"].grad is None
    assert all(p.grad is None for p in model.teacher.parameters())
    columns = [j + 40 * k for k in range(6) for j in (8, 20)]
    assert torch.count_nonzero(model.encoder.patch.weight.grad[:, columns]) == 0
    before = {k: v.detach().clone() for k, v in model.serve(batch["history"]).items()}
    model.teacher = None
    model.latent = None
    model.latent_loading = None
    model.condition_projector = None
    model.observable_loading = None
    model.target_moments = None
    model.condition_moments = None
    model.fixed_moments = None
    after = model.serve(batch["history"])
    for key in before:
        torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)


def test_direct_fixed_and_learned_auxiliary_have_equal_observable_paths():
    batch = fixture()
    torch.manual_seed(141152)
    initial = MatchedModel()
    results = []
    for kind in ("none", "fixed", "jepa"):
        model = copy.deepcopy(initial)
        _, stats = model.loss(batch, kind, 0.2)
        results.append(stats)
    for result in results[1:]:
        torch.testing.assert_close(
            results[0]["observable_loss"], result["observable_loss"], atol=0, rtol=0
        )
        torch.testing.assert_close(
            results[0]["future_conditions"], result["future_conditions"], atol=0, rtol=0
        )


def test_fixed_projection_includes_activity_and_observation_masks():
    batch = fixture()
    model = MatchedModel()
    _, a = model.loss(batch, "fixed", 0.2)
    batch["future"]["stock_mask"][..., 8] = False
    _, b = model.loss(batch, "fixed", 0.2)
    assert not torch.equal(a["fixed_targets"], b["fixed_targets"])


def test_previous_moments_are_read_without_current_batch_self_centering():
    batch = fixture()
    model = MatchedModel()
    old = copy.deepcopy(model.condition_moments.state_dict())
    model.loss(batch, "jepa", 0.2)
    for key, value in old.items():
        torch.testing.assert_close(value, model.condition_moments.state_dict()[key])
