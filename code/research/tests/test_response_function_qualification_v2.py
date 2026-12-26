"""Construct and isolation checks for the real response-function computation."""

import copy
import io

import numpy as np
import torch

from response_function_v2.common import RUN, read
from response_function_v2.model import (
    FunctionCoder,
    blocked_support,
    make_ema,
    tensor_batch,
    update_ema,
)
from response_function_v2.synthetic import episodes


def packet():
    batch = tensor_batch(episodes(131, 4))
    ref = tensor_batch(episodes(132, 1))
    ref = {k: v[0] for k, v in ref.items() if k in ("f", "y", "mask")}
    ref["queries"] = ref["f"][:32]
    return batch, ref


def test_actual_update_changes_basis_with_isolated_ema():
    torch.manual_seed(12)
    m = FunctionCoder()
    ema = make_ema(m)
    before = copy.deepcopy(m.state_dict())
    batch, ref = packet()
    loss, _ = m.loss(batch, ref, ref["queries"])
    loss.backward()
    assert all(p.grad is None for p in ema.parameters())
    assert m.driver[0].weight.grad.abs().sum() > 0
    assert m.response[0].weight.grad.abs().sum() > 0
    torch.optim.AdamW(m.parameters(), lr=0.001).step()
    update_ema(ema, m)
    assert not torch.equal(m.driver[0].weight, before["driver.0.weight"])
    assert all(torch.isfinite(v).all() for v in m.state_dict().values())
    target = ema.estimate(batch, ref["queries"], ref)
    assert target["prediction"].shape == (4, 32, 8)
    assert all(not v.requires_grad for v in target.values())


def test_missing_volume_keeps_return_teacher_exact():
    torch.manual_seed(13)
    m = FunctionCoder()
    batch, ref = packet()
    a = m.estimate(batch, ref["queries"], ref)
    shadow = {k: v.clone() for k, v in batch.items()}
    shadow["mask"][..., 1] = False
    shadow["y"][..., 1] = 0
    b = m.estimate(shadow, ref["queries"], ref)
    torch.testing.assert_close(
        a["prediction"][..., :3], b["prediction"][..., :3], rtol=0, atol=0
    )
    assert not b["supported"][..., 3:].any()


def test_query_outcomes_never_enter_support_fit():
    torch.manual_seed(14)
    m = FunctionCoder()
    batch, ref = packet()
    a = m.estimate(batch, ref["queries"], ref, support_only=True)
    batch["y"][:, ~blocked_support(60)] = 1e5
    b = m.estimate(batch, ref["queries"], ref, support_only=True)
    torch.testing.assert_close(a["coefficients"], b["coefficients"], rtol=0, atol=0)


def test_unknown_and_singular_support_abstains():
    m = FunctionCoder(16)
    batch, ref = packet()
    batch["f"].zero_()
    batch["mask"].zero_()
    out = m.estimate(batch, ref["queries"] + 8, ref)
    assert torch.isfinite(out["prediction"]).all()
    assert not out["supported"].any()
    assert out["weight"].sum() == 0


def test_distance_is_a_function_distance_not_coefficient_distance():
    rng = np.random.default_rng(15)
    b = rng.normal(size=(32, 8))
    d = rng.normal(size=(8, 8))
    rotation = rng.normal(size=(8, 8)) + 4 * np.eye(8)
    changed = np.linalg.solve(rotation, d)
    g = (b @ rotation).T @ (b @ rotation) / 32
    assert (
        abs(np.trace(changed.T @ g @ changed) - np.mean(((b @ d) ** 2).sum(1))) < 1e-9
    )
    assert not np.isclose(np.sum(changed**2), np.sum(d**2))


def test_resume_is_bit_exact_for_optimizer_rng_and_ema():
    batch, ref = packet()

    def create():
        torch.manual_seed(16)
        m = FunctionCoder()
        return (
            m,
            make_ema(m),
            torch.optim.AdamW(m.parameters(), lr=0.001),
            np.random.default_rng(16),
        )

    def steps(m, ema, opt, rng, count):
        for _ in range(count):
            rows = rng.integers(4, size=4)
            sample = {k: v[rows] for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            m.loss(sample, ref, ref["queries"])[0].backward()
            opt.step()
            update_ema(ema, m)

    m, ema, opt, rng = create()
    steps(m, ema, opt, rng, 8)
    a, ae, ao, ar = create()
    steps(a, ae, ao, ar, 4)
    stream = io.BytesIO()
    torch.save(
        {
            "model": a.state_dict(),
            "ema": ae.state_dict(),
            "optimizer": ao.state_dict(),
            "rng": ar.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        },
        stream,
    )
    stream.seek(0)
    saved = torch.load(stream, weights_only=False)
    b, be, bo, br = create()
    b.load_state_dict(saved["model"])
    be.load_state_dict(saved["ema"])
    bo.load_state_dict(saved["optimizer"])
    br.bit_generator.state = saved["rng"]
    torch.set_rng_state(saved["torch_rng"])
    steps(b, be, bo, br, 4)
    for actual, expected in [
        (b.state_dict(), m.state_dict()),
        (be.state_dict(), ema.state_dict()),
    ]:
        assert all(torch.equal(actual[k], expected[k]) for k in actual)
    for key, value in bo.state_dict()["state"].items():
        assert all(
            torch.equal(x, opt.state_dict()["state"][key][name])
            for name, x in value.items()
        )
    assert br.bit_generator.state == rng.bit_generator.state


def test_all_materialized_episode_clocks_and_issuer_exclusions():
    from information_expansion.dataset import View

    v = View("broad")
    records = read(RUN / "data/episodes.json")
    normal = read(RUN / "data/normalization.json")
    prior = set(normal["prior_ciks"])
    for row in records:
        assert row["cik"] not in prior
        assert v.fit[row["asset"]] and v.canonical[row["asset"]]
        assert row["history_start"] < row["cutoff"] < row["issue"] < row["maturity"]
        assert (
            row["maturity"]
            <= {
                "train": "2014-12-31",
                "validation": "2016-12-31",
                "audit": "2018-12-31",
            }[row["role"]]
        )
    assert not set(normal["coder_ciks"]) & prior


def test_ill_conditioned_real_prior_agrees_with_independent_float64_solve():
    from pathlib import Path
    from response_function_v2.train import load_data

    torch.manual_seed(151151)
    model = FunctionCoder(16)
    original = Path(
        "artifacts/research/response_function_qualification_2026-11-15_v1/coders/b16_151151/synthetic_selected.pt"
    )
    state = torch.load(original, weights_only=False, map_location="cpu")
    # Reusing an old fitted state only as an ill-conditioning test fixture;
    # every candidate is initialized afresh from its declared seed.
    model.load_state_dict(state["ema"])
    reference = tensor_batch(load_data("synthetic_reference"))
    with torch.no_grad():
        b = model.basis(reference["f"]).numpy()
        y = model.features(reference["y"]).numpy()
        q = model.basis(reference["queries"]).numpy()
        gram = q.T @ q / len(q) + 0.001 * np.eye(16)
        expected = np.linalg.solve(b.T @ b + 0.1 * gram, b.T @ y)
        actual = model.prior(reference, reference["queries"]).numpy()
    assert np.linalg.cond(b.T @ b + 0.1 * gram) > 1e6
    np.testing.assert_allclose(q @ actual, q @ expected, atol=1e-7, rtol=1e-7)
