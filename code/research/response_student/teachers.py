"""Freeze an existing coder by old observed validation only; never optimize it."""

from __future__ import annotations

import shutil

import numpy as np
import torch

from response_function_v2.controls import basis as quadratic, obs, obs_mask
from response_function_v2.model import FunctionCoder, blocked_support
from response_function_v2.train import load_data
from response_function_v3.geometry import qr_fit, whiten

from .common import RUN, TEACHERS, read, save, sha


def select():
    folder = RUN / "teacher"
    folder.mkdir(exist_ok=True)
    assert not (folder / "selection.json").exists()
    rows = []
    for variant in ("FROZEN", "FINANCIAL", "REHEARSAL", "EXTRA_FINANCIAL"):
        for seed in (151151, 151152):
            name = f"{variant}_{seed}"
            record = read(TEACHERS / f"stage_b_evaluation/{name}_selection.json")
            rows.extend(
                {"parent": name, **r} for r in record["rows"] if not r["debias"]
            )
    chosen = min(rows, key=lambda r: r["observed_validation_mse"])
    fixed_rows = read(TEACHERS / "stage_b_evaluation/QUADRATIC_selection.json")["rows"]
    fixed = min(
        (r for r in fixed_rows if not r["debias"]),
        key=lambda r: r["observed_validation_mse"],
    )
    source = TEACHERS / f"stage_b/{chosen['parent']}/selected.pt"
    shutil.copyfile(source, folder / "checkpoint.pt")
    save(
        folder / "selection.json",
        {
            "neural": chosen,
            "fixed": fixed,
            "candidates": rows,
            "source_checkpoint": str(source),
            "source_sha256": sha(source),
            "copied_sha256": sha(folder / "checkpoint.pt"),
            "selection_clock": "saved2015-2016 observed disjoint validation; no teacher test/audit or2019+ labels",
            "new_teacher_optimizer_updates": 0,
            "scope": "frozen learned-target, not an online EMA function coder",
        },
    )


class Teacher:
    def __init__(self, kind):
        self.kind = kind
        selection = read(RUN / "teacher/selection.json")
        self.penalty = selection["neural" if kind == "J" else "fixed"]["penalty"]
        self.reference = load_data("financial_reference")
        self.queries = self.reference["queries"].astype(float)
        self.model = None
        if kind == "J":
            self.model = FunctionCoder(16)
            checkpoint = torch.load(
                RUN / "teacher/checkpoint.pt", map_location="cpu", weights_only=False
            )
            self.model.load_state_dict(checkpoint["ema"])
            self.model.eval().requires_grad_(False)
        self.white, self.rank = whiten(self.basis(self.queries))
        assert self.rank["full_rank"]
        self.prior = qr_fit(
            (self.basis(self.reference["f"]) @ self.white)[None],
            self.features(self.reference["y"])[None],
            self.mask(self.reference["mask"])[None],
            0.1,
        )[0][0]

    def basis(self, f):
        if self.model is None:
            return quadratic(np.asarray(f).reshape(-1, 3)).reshape(*f.shape[:-1], 10)
        with torch.no_grad():
            return self.model.basis(torch.as_tensor(f, dtype=torch.float64)).numpy()

    def features(self, y):
        if self.model is not None:
            with torch.no_grad():
                return self.model.features(
                    torch.as_tensor(y, dtype=torch.float64)
                ).numpy()
        r, a = (
            np.asarray(y).transpose(2, 0, 1)
            if np.asarray(y).ndim == 3
            else np.asarray(y).T
        )
        fixed = np.stack((np.tanh(r), np.tanh(a), np.tanh(r + a), np.tanh(r * a)), -1)
        return np.concatenate((obs(y), fixed), -1)

    @staticmethod
    def mask(m):
        return np.concatenate(
            (obs_mask(m), np.repeat(m.all(-1, keepdims=True), 4, -1)), -1
        )

    def estimate(self, f, y, mask):
        support = blocked_support(60).numpy()
        f, y, mask = (
            f[:, support].astype(float),
            y[:, support].astype(float),
            mask[:, support],
        )
        valid = self.mask(mask)
        gamma = qr_fit(
            self.basis(f) @ self.white,
            self.features(y),
            valid,
            self.penalty,
            self.prior,
        )[0]
        return (self.basis(self.queries) @ self.white) @ gamma, valid.sum(1) >= 12
