"""Actual corrected-inner-solve update, matched data and exact continuation."""

import copy
import io

import numpy as np
import torch

from response_function_v2.model import tensor_batch
from response_function_v2.train import load_data
from response_function_v3.training import initialize, loss, rehearsal, update


def resources():
    financial = load_data("financial_train_60")
    refs = {
        k: tensor_batch(load_data(k + "_reference")) for k in ("financial", "synthetic")
    }
    return financial, refs


def test_real_post_update_has_finite_nonzero_basis_gradient_and_isolated_ema():
    model, ema, opt, rng, _ = initialize(151151)
    data, refs = resources()
    before = copy.deepcopy(model.state_dict())
    update(model, ema, opt, rng, "REHEARSAL", data, refs)
    assert model.driver[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in ema.parameters())
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    assert not torch.equal(before["driver.0.weight"], model.driver[0].weight)


def test_rehearsal_exposes_observations_only_and_primary_rng_is_matched():
    packet = rehearsal(155151999, 4)
    assert set(packet) == {"f", "y", "mask"}
    assert packet["f"].shape == (4, 60, 3)
    data, refs = resources()
    rngs = [np.random.default_rng(17) for _ in range(3)]
    for _ in range(20):
        rows = [r.integers(len(data["f"]), size=16) for r in rngs]
        seeds = [r.integers(1_000_000_000) for r in rngs]
        assert np.array_equal(rows[0], rows[1]) and np.array_equal(rows[1], rows[2])
        assert seeds[0] == seeds[1] == seeds[2]
        rehearsal(int(seeds[1]), 16)
        np.random.default_rng(seeds[2]).integers(len(data["f"]), size=16)
    assert (
        rngs[0].bit_generator.state
        == rngs[1].bit_generator.state
        == rngs[2].bit_generator.state
    )
    model, *_ = initialize(151151)
    batch = tensor_batch(packet)
    a = loss(model, batch, refs["synthetic"])[0]
    assert torch.isfinite(a)


def test_exact_interrupted_resume_of_actual_rehearsal_update():
    data, refs = resources()
    m, e, o, r, _ = initialize(151151)
    for _ in range(8):
        update(m, e, o, r, "REHEARSAL", data, refs)
    a, ae, ao, ar, _ = initialize(151151)
    for _ in range(4):
        update(a, ae, ao, ar, "REHEARSAL", data, refs)
    stream = io.BytesIO()
    torch.save(
        {
            "m": a.state_dict(),
            "e": ae.state_dict(),
            "o": ao.state_dict(),
            "r": ar.bit_generator.state,
            "t": torch.get_rng_state(),
        },
        stream,
    )
    stream.seek(0)
    saved = torch.load(stream, weights_only=False)
    b, be, bo, br, _ = initialize(151151)
    b.load_state_dict(saved["m"])
    be.load_state_dict(saved["e"])
    bo.load_state_dict(saved["o"])
    br.bit_generator.state = saved["r"]
    torch.set_rng_state(saved["t"])
    for _ in range(4):
        update(b, be, bo, br, "REHEARSAL", data, refs)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in m.state_dict().items())
    assert all(torch.equal(v, be.state_dict()[k]) for k, v in e.state_dict().items())
    assert br.bit_generator.state == r.bit_generator.state
    for k, v in o.state_dict()["state"].items():
        assert all(torch.equal(x, bo.state_dict()["state"][k][j]) for j, x in v.items())


def test_no_joint_activity_observation_retains_finite_return_loss():
    data, refs = resources()
    packet = {k: v[:4].copy() for k, v in data.items() if k in ("f", "y", "mask")}
    packet["mask"][..., 1] = False
    packet["y"][..., 1] = 0
    model, *_ = initialize(151151)
    value, _ = loss(model, tensor_batch(packet), refs["financial"])
    assert torch.isfinite(value)
    value.backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
