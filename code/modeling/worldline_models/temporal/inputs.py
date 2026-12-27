from __future__ import annotations

import numpy as np
import torch

from worldline_models.revision.data import RevisionData


class TemporalInputs:
    """Small calendar panel on device; materialize only the requested causal windows."""

    def __init__(self, data: RevisionData, config: dict, device: str = "cpu"):
        self.data, self.config, self.device = data, config, torch.device(device)
        self.history = config["history_sessions"]
        if not 2 <= self.history <= data.config["history_sessions"]:
            raise ValueError("History must fit the frozen eligibility support")
        self.n_assets = len(data.config["target_assets"])
        self.n_updates = len(data.config["update_assets"])
        self.fit_ids = data.split_ids("fit")
        origins = data.origins[self.fit_ids]
        support = np.unique((origins[:, None] + np.arange(1 - self.history, 1)).ravel())
        values, observed = data.values[support], data.observed[support]
        count = np.maximum(observed.sum(axis=0), 1)
        self.mean = (values * observed).sum(axis=0, dtype=np.float64) / count
        self.std = np.sqrt((((values - self.mean) ** 2) * observed).sum(axis=0) / count)
        self.std = np.maximum(self.std, 1e-6)
        standardized = np.where(data.observed, (data.values - self.mean) / self.std, 0)
        ages = np.zeros_like(standardized)
        for i in range(1, len(ages)):
            ages[i] = np.where(data.observed[i], 0, ages[i - 1] + 1)
        ages = np.minimum(np.log1p(ages) / np.log1p(self.history), 1)
        panel = np.stack([standardized, data.observed, ages], axis=-1).astype(np.float32)
        self.panel = torch.tensor(panel, device=self.device)
        self.origins = torch.tensor(data.origins, device=self.device)
        self.offsets = torch.arange(1 - self.history, 1, device=self.device)
        change_slice = slice(self.n_assets, self.n_assets + self.n_updates)
        update_values = np.where(
            data.update_observed,
            (data.updates - self.mean[change_slice]) / self.std[change_slice],
            0,
        )
        self.updates = torch.tensor(
            np.concatenate([update_values, data.update_observed], axis=1),
            dtype=torch.float32,
            device=self.device,
        )
        self.target_scale = np.maximum(data.targets[self.fit_ids].std(axis=0), 1e-8)
        self.target = torch.tensor(
            data.targets / self.target_scale, dtype=torch.float32, device=self.device
        )
        history, _ = data.history(np.arange(len(data.origins)), self.history)
        decay = 1 - 2 / (data.config["baseline"]["ewma_span"] + 1)
        weights = decay ** np.arange(self.history - 1, -1, -1)
        weights /= weights.sum()
        variance = (history[:, :, : self.n_assets] ** 2 * weights[None, :, None]).sum(axis=1)
        risk = np.sqrt(np.maximum(variance, 1e-12) * data.config["target_sessions"])
        self.risk_numpy = risk
        self.risk = torch.tensor(risk / self.target_scale, dtype=torch.float32, device=self.device)
        # A context-only update row, reconstructed from the permitted update and retained levels.
        # Never read the true t+1 target-ETF observations for this view.
        rows = panel[data.origins].copy()
        rows[:] = 0
        rows[:, : self.n_assets, 2] = 1 / np.log1p(self.history)
        rows[:, change_slice, 0] = update_values
        rows[:, change_slice, 1] = data.update_observed
        rows[:, change_slice, 2] = np.where(
            data.update_observed, 0, ages[data.origins + 1, change_slice]
        )
        assets = data.config["target_assets"] + data.config["update_assets"]
        for j, asset in enumerate(data.config["level_assets"]):
            level_column = len(assets) + j
            update_column = data.config["update_assets"].index(asset)
            mask = (
                data.observed[data.origins, level_column] & data.update_observed[:, update_column]
            )
            level = data.values[data.origins, level_column] + data.updates[:, update_column]
            rows[:, level_column, 0] = np.where(
                mask, (level - self.mean[level_column]) / self.std[level_column], 0
            )
            rows[:, level_column, 1] = mask
            rows[:, level_column, 2] = np.where(
                mask,
                0,
                np.minimum(
                    np.log1p(
                        np.expm1(ages[data.origins, level_column] * np.log1p(self.history)) + 1
                    )
                    / np.log1p(self.history),
                    1,
                ),
            )
        self.update_rows = torch.tensor(rows, device=self.device)

    def batch(self, ids: np.ndarray | torch.Tensor, *, future: bool = False) -> dict:
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        origins = self.origins[ids]
        result = {
            "history": self.panel[origins[:, None] + self.offsets],
            "update": self.updates[ids],
            "risk": self.risk[ids],
            "target": self.target[ids],
            "update_row": self.update_rows[ids],
        }
        if future:
            offsets = torch.arange(2, 2 + self.data.config["target_sessions"], device=self.device)
            result["future"] = self.panel[origins[:, None] + offsets]
        return result

    def state(self) -> dict:
        return {
            "mean": self.mean,
            "std": self.std,
            "target_scale": self.target_scale,
            "history_sessions": self.history,
            "fit_origin_count": len(self.fit_ids),
            "risk_history_sessions": self.history,
            "normalization": "unique sessions in fit-origin histories, observed values only",
        }
