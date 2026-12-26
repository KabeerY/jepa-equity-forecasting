"""Exercise the actual downstream serve/loss path on fit-period data only."""

import time

import numpy as np
import torch

from .common import CONFIG, RUN, read, save
from .data import Cache
from .downstream import business_input, predict, transforms
from .learning import setup
from .model import Downstream


def main():
    setup(151180)
    data = Cache("fit")
    ids = np.arange(len(data))
    normal = transforms(data, ids)
    rows = np.random.default_rng(151180).choice(ids, 64, replace=False)
    model = Downstream(read(CONFIG)["width"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    center = torch.tensor(normal["target_center"], dtype=torch.float32)
    scale = torch.tensor(normal["target_scale"], dtype=torch.float32)
    elapsed = []
    for i in range(30):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = center + scale * model(data.h(rows), business_input(data, rows, normal))
        target = torch.tensor(data.arrays["target"][rows] - data.arrays["baseline"][rows], dtype=torch.float32)
        difference = output - target
        loss = ((difference[:, 0] - difference[:, 1]).abs() / normal["fcf_scale"] + .25 * (difference.abs() / scale).sum(-1)).mean()
        loss.backward()
        assert torch.isfinite(loss) and model.encoder.patch.weight.grad.abs().sum() > 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if i >= 10:
            elapsed.append(time.perf_counter() - start)
    # The serving call receives only inputs, past baseline and fitted constants.
    h = data.h(rows)
    original_target = data.arrays.pop("target")
    values = predict(model, data, normal, rows)
    data.arrays["target"] = original_target
    assert np.isfinite(values).all()
    assert h["stock"].shape == (64, 126, 12)
    result = {"fit_only_disposable_optimizer_updates": 30, "future_targets_absent_during_serve": True, "encoder_gradient_nonzero": True, "downstream_step_ms_mean": 1000 * float(np.mean(elapsed)), "output_flows": list(values.shape), "full_neural_parameters": sum(p.numel() for p in model.parameters())}
    save(RUN / "downstream_preflight.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
