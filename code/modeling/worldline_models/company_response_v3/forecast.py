"""History-only canonical panel forecasts; future packets never enter this interface."""

from __future__ import annotations

import numpy as np
import torch

from .objectives import tensor_batch
from .scenarios import sample


@torch.no_grad()
def issue(data, forecaster, origin, lead=0, *, count=256, seed=61113071, mode="historical"):
    history = data.batch([int(origin)], lead)
    if getattr(forecaster, "price_only", False):
        history["facts"][:] = 0
        history["facts_observed"][:] = False
        history["facts_age"][:] = 999
    direct = getattr(forecaster, "arm", None) in ("D", "EWMA", "RIDGE", "PCA_RIDGE")
    factors, noise = sample(data, [origin], lead, count=count, seed=seed, direct=direct, mode=mode)
    if isinstance(forecaster, torch.nn.Module):
        forecaster.eval()
        state = forecaster.encode(tensor_batch(history))
        daily = forecaster.paths(state, factors, noise, lead=lead)[0].double().numpy()
        state = {k: v[0].detach().cpu().numpy() for k, v in state.items()}
    else:
        daily, state = forecaster.forecast(
            data, history, origin, lead, factors[0].numpy(), noise[0].numpy(), seed
        )
    terminal = np.cumprod(1 + daily, axis=-1)[..., [0, 4, 19]] - 1
    if not isinstance(forecaster, torch.nn.Module):
        terminal = forecaster.terminal(terminal, history)
    return {
        "daily": daily,
        "terminal": terminal,
        "state": state,
        "present": history["present"][0],
        "origin": int(origin),
        "lead": int(lead),
        "scenario_seed": seed,
        "scenario_count": count,
        "scenario_mode": mode,
    }
