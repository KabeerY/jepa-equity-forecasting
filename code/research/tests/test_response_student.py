from __future__ import annotations

import copy

import numpy as np
import torch

from response_function_v2.model import blocked_support
from response_student.common import RUN, read
from response_student.data import Dataset, mature
from response_student.fit import pack, restore, tensor_digest
from response_student.model import initialize, update
from response_student.teachers import Teacher


def examples(arm="J"):
    return Dataset("fit").batch(np.arange(4), arm)


def test_maturity_does_not_saturate_at_file_end_or_cross_segment():
    class View:
        sessions = np.array([f"2018-{j:03}" for j in range(250)])
        segment = np.r_[np.zeros(200, int), np.ones(50, int)]

    np.testing.assert_array_equal(
        mature(View(), np.array([130, 139, 189]), "9999"), [True, False, False]
    )


def test_teachers_ignore_query_outcomes_and_missing_activity_preserves_returns():
    data = Dataset("fit").data
    f, y, mask = [np.asarray(data[k][:4]).copy() for k in ("f", "y", "mask")]
    for kind in ("F", "J"):
        teacher = Teacher(kind)
        before = teacher.estimate(f, y, mask)
        changed = y.copy()
        changed[:, ~blocked_support(60).numpy()] = 1e5
        after = teacher.estimate(f, changed, mask)
        np.testing.assert_array_equal(before[0], after[0])
        missing = mask.copy()
        missing[..., 1] = False
        no_volume = teacher.estimate(f, y, missing)
        np.testing.assert_allclose(
            before[0][..., :3], no_volume[0][..., :3], atol=1e-9, rtol=1e-9
        )
        assert not no_volume[1][:, 3:].any()


def test_common_warmup_and_teacher_isolation_actual_updates():
    queries = np.load(RUN / "teacher/queries.npy")
    results = []
    for arm in ("D", "F", "J", "P"):
        model, opt = initialize(151151, queries)
        batch = examples(arm)
        for step in range(2):
            update(model, opt, batch, arm, 0.0, step)
        assert all(p.grad is None for p in model.packet_teacher.parameters())
        results.append(tensor_digest(model.state_dict()))
    assert len(set(results)) == 1


def test_actual_post_update_auxiliary_gradients_and_no_serving_teacher():
    queries = np.load(RUN / "teacher/queries.npy")
    for arm in ("F", "J", "P"):
        model, opt = initialize(151151, queries)
        batch = examples(arm)
        before = tensor_digest(model.encoder.state_dict())
        weight, metrics = update(model, opt, batch, arm, 0.0, 20)
        assert 0 < weight <= 1 and metrics["auxiliary_norm"] > 1e-10
        assert tensor_digest(model.encoder.state_dict()) != before
        model.packet_teacher.forward = lambda *_: (_ for _ in ()).throw(
            AssertionError("Future teacher in serving")
        )
        with torch.no_grad():
            result = model.serve(batch["history"])
        assert torch.isfinite(result["forecast"]).all()


def test_exact_resume_crosses_auxiliary_calibration():
    queries = np.load(RUN / "teacher/queries.npy")
    batch = examples("J")
    model, opt = initialize(151152, queries)
    weight = 0.0
    for step in range(24):
        weight, _ = update(model, opt, batch, "J", weight, step)
    expected, expected_weight = copy.deepcopy(model.state_dict()), weight
    first, first_opt = initialize(151152, queries)
    weight = 0.0
    for step in range(12):
        weight, _ = update(first, first_opt, batch, "J", weight, step)
    saved = copy.deepcopy(pack(first, first_opt, 12, weight, [], {}, "test"))
    restored, restored_opt = initialize(151152, queries)
    restore(saved, restored, restored_opt)
    for step in range(saved["cursor"], 24):
        weight, _ = update(restored, restored_opt, batch, "J", weight, step)
    assert weight == expected_weight
    for key, value in expected.items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)


def test_prepared_cutoffs_prior_lineages_and_input_only_cache():
    from behavior_completion.data import source_view

    view = source_view()
    forbidden = set(read(RUN / "data_manifest.json")["prior_ciks_excluded"])
    for fold in view.folds:
        data = Dataset(fold)
        raw = data.data
        assert mature(view, raw["issue"], view.folds[fold][1]).all()
        assert set(view.ciks[raw["asset"]]).isdisjoint(forbidden)
        if fold == "fit":
            assert view.fit[raw["asset"]].all()
        assert not any(
            key.startswith(("future", "aux", "target")) for key in data.history
        )
