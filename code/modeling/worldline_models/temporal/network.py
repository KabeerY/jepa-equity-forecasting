from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F


class SequenceEncoder(nn.Module):
    def __init__(self, features: int, width: int, patch: int, operator: str):
        super().__init__()
        self.patch, self.operator = patch, operator
        self.project = nn.Sequential(nn.Linear(features * patch, width), nn.GELU())
        if operator == "gru":
            self.sequence = nn.GRU(width, width, batch_first=True)
        elif operator == "tcn":
            self.sequence = nn.ModuleList(
                [nn.Conv1d(width, width, kernel_size=3, dilation=d) for d in (1, 2, 4, 8, 16, 32)]
            )
        elif operator == "attention":
            self.sequence = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    width,
                    nhead=4,
                    dim_feedforward=2 * width,
                    dropout=0,
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=2,
                enable_nested_tensor=False,
            )
        else:
            raise ValueError(f"Unknown temporal operator {operator}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padding = (-x.shape[1]) % self.patch
        x = F.pad(x, (0, 0, padding, 0))
        x = self.project(x.reshape(x.shape[0], x.shape[1] // self.patch, -1))
        if self.operator == "gru":
            return self.sequence(x)[1][-1]
        if self.operator == "tcn":
            x = x.transpose(1, 2)
            for layer in self.sequence:
                x = x + F.gelu(layer(F.pad(x, (2 * layer.dilation[0], 0))))
            return x[:, :, -1]
        positions = torch.arange(x.shape[1], dtype=x.dtype, device=x.device)
        frequencies = torch.exp(
            torch.arange(0, x.shape[2], 2, dtype=x.dtype, device=x.device)
            * (-9.210340372 / x.shape[2])
        )
        phase = positions[:, None] * frequencies
        positional = torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(1)
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool), 1)
        return self.sequence(x + positional, mask=mask, is_causal=True)[:, -1]


class FinancialEncoder(nn.Module):
    def __init__(self, config: dict, n_assets: int = 8, n_context: int = 9):
        super().__init__()
        width = config["width"]
        self.n_assets, self.relation = n_assets, config["relation"]
        self.asset_time = SequenceEncoder(3, width, config["patch_sessions"], config["operator"])
        self.context_time = SequenceEncoder(
            n_context * 3, width, config["patch_sessions"], config["operator"]
        )
        self.asset_identity = nn.Embedding(n_assets, config["asset_embedding_width"])
        if self.relation == "set":
            self.asset_attention = nn.MultiheadAttention(width, 4, dropout=0, batch_first=True)
        elif self.relation not in {"pool", "none"}:
            raise ValueError("Relation must be none, pool or set")
        self.merge = nn.Sequential(
            nn.Linear(3 * width + config["asset_embedding_width"], width),
            nn.GELU(),
            nn.LayerNorm(width),
        )

    def forward(self, panel: torch.Tensor) -> torch.Tensor:
        batch, steps = panel.shape[:2]
        assets = panel[:, :, : self.n_assets].permute(0, 2, 1, 3).reshape(-1, steps, 3)
        asset_state = self.asset_time(assets).reshape(batch, self.n_assets, -1)
        context = self.context_time(panel[:, :, self.n_assets :].flatten(2))
        if self.relation == "pool":
            peers = asset_state.mean(dim=1, keepdim=True).expand_as(asset_state)
        elif self.relation == "set":
            peers = self.asset_attention(asset_state, asset_state, asset_state, need_weights=False)[
                0
            ]
        else:
            peers = torch.zeros_like(asset_state)
        identities = self.asset_identity.weight[None].expand(batch, -1, -1)
        return self.merge(
            torch.cat(
                [asset_state, context[:, None].expand_as(asset_state), peers, identities], dim=-1
            )
        )


class RevisionHead(nn.Module):
    def __init__(self, config: dict, n_updates: int = 7):
        super().__init__()
        width = config["width"]
        self.update = nn.Sequential(nn.Linear(2 * n_updates, width), nn.GELU())
        self.combine = nn.Sequential(
            nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, state: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        context = self.update(update)[:, None].expand_as(state)
        return state + self.combine(torch.cat([state, context, state * context], dim=-1))


class GaussianHead(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.mean_bound, self.scale_bound = (
            config["mean_bound_risk_units"],
            config["log_scale_bound"],
        )
        self.net = nn.Sequential(
            nn.Linear(config["width"], config["width"]), nn.GELU(), nn.Linear(config["width"], 2)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state: torch.Tensor, risk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(state)
        mean = self.mean_bound * risk * raw[..., 0].tanh()
        sigma = risk * torch.exp(self.scale_bound * raw[..., 1].tanh())
        return mean, sigma


class TemporalModel(nn.Module):
    def __init__(self, config: dict, n_assets: int = 8, n_context: int = 9, n_updates: int = 7):
        super().__init__()
        self.config = config
        self.encoder = FinancialEncoder(config, n_assets, n_context)
        self.revision = RevisionHead(config, n_updates)
        self.head = GaussianHead(config)
        self.predictor = nn.Sequential(
            nn.Linear(config["width"], 2 * config["width"]),
            nn.GELU(),
            nn.Linear(2 * config["width"], config["width"]),
        )

    def forward(self, batch: dict, revised: bool = True) -> dict:
        state = self.encoder(batch["history"])
        mean, sigma = self.head(state, batch["risk"])
        out = {"state": state, "initial_mean": mean, "initial_sigma": sigma}
        if revised:
            if self.config["revision_mode"] == "state_update":
                revised_state = self.revision(state, batch["update"])
            elif self.config["revision_mode"] == "reencode":
                revised_state = self.encoder(
                    torch.cat([batch["history"], batch["update_row"][:, None]], dim=1)
                )
            else:
                raise ValueError("Unknown revision mode")
            mean, sigma = self.head(revised_state, batch["risk"])
            out.update(revised_state=revised_state, revised_mean=mean, revised_sigma=sigma)
        return out


def make_teacher(model: TemporalModel) -> FinancialEncoder:
    teacher = copy.deepcopy(model.encoder)
    teacher.requires_grad_(False)
    return teacher.eval()


@torch.no_grad()
def update_teacher(teacher: FinancialEncoder, model: TemporalModel, decay: float) -> None:
    for target, online in zip(teacher.parameters(), model.encoder.parameters(), strict=True):
        target.lerp_(online, 1 - decay)


def date_variance_penalty(state: torch.Tensor, floor: float) -> torch.Tensor:
    # Center over dates separately for each asset: static asset IDs cannot meet this constraint.
    variance = state.var(dim=0, unbiased=False)
    return F.relu(floor - torch.sqrt(variance + 1e-4)).mean()


def observable_loss(mean: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    levels = torch.arange(1, 10, device=mean.device, dtype=mean.dtype) / 10
    normal_quantiles = torch.tensor(
        [
            -1.2815516,
            -0.8416212,
            -0.5244005,
            -0.2533471,
            0,
            0.2533471,
            0.5244005,
            0.8416212,
            1.2815516,
        ],
        device=mean.device,
        dtype=mean.dtype,
    )
    error = target[..., None] - mean[..., None] - sigma[..., None] * normal_quantiles
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def training_loss(
    model: TemporalModel, teacher: FinancialEncoder | None, batch: dict, arm: str, config: dict
) -> tuple[torch.Tensor, dict]:
    if arm not in "ABCD" or len(arm) != 1:
        raise ValueError("Arm must be A, B, C or D")
    updated, jepa = arm in {"B", "D"}, arm in {"C", "D"}
    out = model(batch, revised=updated)
    observed = observable_loss(out["initial_mean"], out["initial_sigma"], batch["target"])
    if updated:
        observed = (
            observed + observable_loss(out["revised_mean"], out["revised_sigma"], batch["target"])
        ) / 2
    auxiliary = observed.new_zeros(())
    if jepa:
        if teacher is None or "future" not in batch:
            raise ValueError("JEPA training requires a stopped teacher and future-only targets")
        with torch.no_grad():
            target = teacher(batch["future"])
        auxiliary = F.mse_loss(model.predictor(out["state"]), target)
        if updated:
            auxiliary = (auxiliary + F.mse_loss(model.predictor(out["revised_state"]), target)) / 2
    regularizer = date_variance_penalty(out["state"], config["date_variance_floor"])
    loss = (
        observed + config["jepa_weight"] * auxiliary + config["date_variance_weight"] * regularizer
    )
    return loss, {
        "observable": observed.detach(),
        "jepa": auxiliary.detach(),
        "date_variance": regularizer.detach(),
    }
