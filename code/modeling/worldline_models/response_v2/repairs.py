"""Matched readout, lawful-history summary and full re-encoding controls."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import fields
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .schema import digest
from .state import HistoryBatch
from .system import EncodedIssue, ForecastSystem

KINDS = ("state_only", "raw_history_summary", "full_reencode")
READOUT_SEED = 63111


def verify_parent_computation(
    snapshot: Path, checkpoint: dict, *, cases, case_contract: dict, data_contract: dict
):
    current = Path(__file__).parent
    checked = {}
    for name in (
        "state.py",
        "system.py",
        "features.py",
        "transforms.py",
        "factors.py",
        "objectives.py",
    ):
        original = snapshot / name
        if not original.is_file() or original.read_bytes() != (current / name).read_bytes():
            raise ValueError("Parent model computation differs: " + name)
        checked[name] = hashlib.sha256(original.read_bytes()).hexdigest()

    # Only the unused A4 prior changed after the first engineering snapshot.
    # Compare the actually used causal history/target methods structurally.
    def methods(path):
        parsed = ast.parse(path.read_text())
        wanted = {
            "CaseBook": {"history", "present", "batch", "scenario_inputs", "factor_law"},
            "OutcomeBook": {"packet", "batch", "origins"},
        }
        if checkpoint["contract"]["config"]["arm"] == "A4":
            wanted["CaseBook"] |= {"prior", "prior_support", "_prior_vector", "prior_manifest"}
        result = {}
        for node in parsed.body:
            if isinstance(node, ast.ClassDef) and node.name in wanted:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name in wanted[node.name]:
                        result[node.name + "." + item.name] = ast.dump(
                            item, include_attributes=False
                        )
        return result

    before, after = methods(snapshot / "cases.py"), methods(current / "cases.py")
    if before != after:
        raise ValueError("Parent history, prior or target computation differs")
    checked["cases_used_methods"] = digest(before)
    contract = checkpoint["contract"]
    if (
        contract["transforms_hash"] != cases.transforms.content_hash
        or contract["cases"] != case_contract
        or contract["data"] != data_contract
    ):
        raise ValueError(
            "Repair data, fit issuers, target support or transform differs from its parent"
        )
    return checked


def _one(history: HistoryBatch, index: int) -> HistoryBatch:
    return HistoryBatch(
        **{
            field.name: (
                getattr(history, field.name)[index : index + 1]
                if torch.is_tensor(getattr(history, field.name))
                else getattr(history, field.name)
            )
            for field in fields(history)
        }
    )


def _history_key(history: HistoryBatch) -> str:
    h = hashlib.sha256()
    for field in fields(history):
        if field.name == "lead":
            continue  # The shared encoder does not use the lead; its head does.
        value = getattr(history, field.name)
        if torch.is_tensor(value):
            h.update(str((field.name, tuple(value.shape), value.dtype)).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def history_summary(history: HistoryBatch) -> torch.Tensor:
    """216 current/mean/admission coordinates spanning the same 126 sessions."""
    parts = []
    b, n = history.values.shape[:2]
    for values, mask in (
        (history.values, history.mask),
        (
            history.context[:, None].expand(-1, n, -1, -1),
            history.context_mask[:, None].expand(-1, n, -1, -1),
        ),
    ):
        parts.append(values[:, :, -1])
        means, fractions = [], []
        for width in (5, 20, 63, 126):
            observed = mask[:, :, -width:].bool()
            count = observed.sum(-2)
            means.append(
                torch.where(observed, values[:, :, -width:], 0).sum(-2) / count.clamp_min(1)
            )
            fractions.append(count / width)
        parts.extend(means)
        parts.extend(fractions)
    result = torch.cat(parts, -1)
    if result.shape != (b, n, 216):
        raise ValueError("Unexpected lawful-history summary shape")
    return result


class RepairSystem(ForecastSystem):
    embedding_active = False

    def __init__(self, transforms, parent: dict, kind: str, *, cache: dict | None = None):
        if kind not in KINDS:
            raise ValueError("Unknown repair control")
        parent_arm = parent["contract"]["config"]["arm"]
        base = parent_arm if parent_arm in ("D0", "A4") else "A0"
        super().__init__(transforms, base)
        self.load_state_dict(parent["model"])
        self.parent_arm, self.kind = parent_arm, kind
        self.frozen_states = {} if cache is None else cache
        # Exactly the same fresh readout tensors in every parent/kind contrast.
        with torch.random.fork_rng():
            torch.manual_seed(READOUT_SEED)
            fresh = ForecastSystem(transforms, base)
            self.core.head, self.direct_head = fresh.core.head, fresh.direct_head
            self.raw_projection = nn.Sequential(nn.Linear(216, 64), nn.GELU())
        self.requires_grad_(False)
        self.core.head.requires_grad_(True)
        self.direct_head.requires_grad_(True)
        if kind == "raw_history_summary":
            self.raw_projection.requires_grad_(True)
        elif kind == "full_reencode":
            for module in (self.core.asset, self.core.market, self.core.fuse, self.core.value_map):
                module.requires_grad_(True)

    def encode(self, history: HistoryBatch, prior=None) -> EncodedIssue:
        if self.kind == "full_reencode":
            z, c, pool = self.core.encode(history)
        else:
            states = []
            was_training = self.core.training
            self.core.eval()
            for row in range(len(history.values)):
                one = _one(history, row)
                key = _history_key(one)
                if key not in self.frozen_states:
                    with torch.no_grad():
                        self.frozen_states[key] = tuple(
                            v.detach().clone() for v in self.core.encode(one)
                        )
                states.append(self.frozen_states[key])
            self.core.train(was_training)
            z, c, pool = [torch.cat([v[i] for v in states]) for i in range(3)]
        if self.kind == "raw_history_summary":
            z = z + self.raw_projection(history_summary(history))
        b, n, _ = z.shape
        combined = torch.cat(
            [
                z,
                c[:, None].expand(-1, n, -1),
                pool[:, None].expand(-1, n, -1),
                history.lead[:, None, None].expand(-1, n, 1),
            ],
            -1,
        )
        response, direct = self.core.head(combined), self.direct_head(combined)
        intercept = response[..., 0]
        if self.arm == "A4":
            if prior is None:
                raise ValueError("Prior/residual repair needs the same lawful prior")
            intercept = intercept + prior[..., 0] / 5
        return EncodedIssue(
            z,
            c,
            pool,
            combined,
            intercept,
            response[..., 1:4],
            F.softplus(response[..., 4]) + 0.05,
            direct[..., 0],
            F.softplus(direct[..., 1]) + 0.05,
        )

    def auxiliary(self, state, history, labels, **kwargs):
        return state.intercept.sum() * 0, {
            "supported_assets": 0,
            "candidate_assets": int(labels.valid.sum()),
            "objective": "observable_only_repair",
        }

    @torch.no_grad()
    def update_teacher(self):
        # No embedding target is optimized in a readout repair.
        return None
