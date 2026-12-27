"""One common encoder; no EMA, fitted future function or serving-time targets."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from information_expansion.model import Encoder
from worldline_models.regularizers import SIGReg

from .data import Q_NAMES


def whole_lineage_mask(history, family):
    h = {k: v.clone() for k, v in history.items()}
    hidden = {"stock": torch.zeros_like(h["stock_mask"]), "context": torch.zeros_like(h["context_mask"]), "facts": torch.zeros_like(h["facts_mask"])}
    if family == 0:
        # Dollar volume and impact also depend on price. Relative volume does not.
        fields = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]
        hidden["stock"][..., fields] = True
        h["counts"].zero_()
    elif family == 1:
        fields = [8, 9, 10]
        hidden["stock"][..., fields] = True
    elif family == 2:
        hidden["context"][:] = True
        hidden["stock"][..., 4:8] = True
        h["counts"].zero_()
    elif family == 3:
        hidden["facts"][:] = True
        for key in ("facts_known", "facts_age", "facts_period_age"):
            h[key].zero_()
    else:
        raise ValueError(family)
    for name in ("stock", "context", "facts"):
        hidden[name] &= history[name + "_mask"]
        h[name] = h[name].masked_fill(hidden[name], 0)
        # Mask all selected lineage cells, including already-missing cells, so
        # the original missingness pattern cannot reveal the held-out values.
    if family == 0:
        h["stock_mask"][..., fields] = False
        h["stock_age"][..., fields] = 1
    elif family == 1:
        h["stock_mask"][..., fields] = False
        h["stock_age"][..., fields] = 1
    elif family == 2:
        h["context_mask"][:] = False
        h["context_age"][:] = 1
        h["stock_mask"][..., 4:8] = False
        h["stock_age"][..., 4:8] = 1
    else:
        h["facts_mask"][:] = False
    return h, hidden


class Pretrainer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["width"]
        self.encoder = Encoder(width)
        self.supervised = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(Q_NAMES)))
        self.predictor = nn.Sequential(nn.Linear(width + 3, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.decoder = nn.Linear(width, 126 * 20 + 8)
        self.regularizer = SIGReg(width, num_slices=cfg["jepa_sigreg_slices"], num_points=cfg["jepa_sigreg_points"], t_max=cfg["jepa_sigreg_limit"], seed=151180)
        self.alpha = cfg["jepa_sigreg_weight"]

    def jepa(self, history, future, horizon_index, keep_gradients=False):
        z = self.encoder(history)
        u = self.encoder(future)
        horizon = F.one_hot(torch.full((len(z),), horizon_index, device=z.device), 3).to(z.dtype)
        p = self.predictor(torch.cat([z, horizon], -1))
        if keep_gradients:
            z.retain_grad()
            u.retain_grad()
        prediction = F.l1_loss(p, u)
        regularization = (self.regularizer(z) + self.regularizer(u) + self.regularizer(p)) / 3
        return (1 - self.alpha) * prediction + self.alpha * regularization, {"prediction": prediction.detach(), "regularization": regularization.detach(), "z": z, "u": u, "p": p}

    def supervised_loss(self, history, q, valid):
        prediction = self.supervised(self.encoder(history))
        error = F.smooth_l1_loss(prediction, q, reduction="none")
        groups = []
        for a, b in ((0, 20), (20, len(Q_NAMES))):
            mask = valid[:, a:b]
            if mask.any():
                groups.append(error[:, a:b][mask].mean())
        return torch.stack(groups).mean()

    def reconstruction_loss(self, history, family):
        masked, hidden = whole_lineage_mask(history, family)
        prediction = self.decoder(self.encoder(masked))
        target = torch.cat([history["stock"].flatten(1), history["context"].flatten(1), history["facts"]], -1)
        valid = torch.cat([hidden["stock"].flatten(1), hidden["context"].flatten(1), hidden["facts"]], -1)
        return (prediction - target).square()[valid].mean() if valid.any() else prediction.sum() * 0


class Downstream(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.encoder = Encoder(width)
        self.head = nn.Sequential(nn.Linear(width + 19, width), nn.GELU(), nn.Linear(width, 2))

    def forward(self, history, business):
        return self.head(torch.cat([self.encoder(history), business], -1))

    def serve(self, history, business, baseline, center, scale):
        return baseline + center + scale * self(history, business)


def effective_rank(values):
    x = values - values.mean(0)
    eigen = torch.linalg.eigvalsh(x.T @ x / max(len(x) - 1, 1)).clamp_min(0)
    probabilities = eigen / eigen.sum().clamp_min(1e-12)
    return (-(probabilities * probabilities.clamp_min(1e-12).log()).sum()).exp().item()
