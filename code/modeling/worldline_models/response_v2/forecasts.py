"""History-only panel inference and immutable, explicitly retrospective replay."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .artifacts import write_bytes, write_json
from .cases import CaseBook
from .schema import ForecastCase, ForecastReceipt, digest
from .system import ForecastSystem


@dataclass
class PanelForecast:
    paths: np.ndarray  # S,N,20 decimal simple capital returns
    supported: np.ndarray
    reasons: list[str | None]
    issue_index: int
    origin_index: int
    lead: int
    seed: int
    model_id: str
    model_hash: str

    def __post_init__(self):
        if (
            self.paths.ndim != 3
            or self.paths.shape[1] != len(self.supported)
            or self.paths.shape[-1] != 20
            or len(self.reasons) != len(self.supported)
        ):
            raise ValueError("Misaligned joint forecast panel")
        if not np.isfinite(self.paths).all() or np.any(self.paths < -1):
            raise ValueError("Invalid capital-return scenario path")


@torch.no_grad()
def neural_forecast(
    model: ForecastSystem,
    cases: CaseBook,
    origin: int,
    correlations: dict,
    *,
    model_hash: str,
    lead: int = 0,
    count: int = 512,
    seed: int = 61112061,
) -> PanelForecast:
    model.eval()
    history, issues, names = cases.batch(np.asarray([origin]), lead=lead, training=False)
    if cases.features.panel.sessions[int(issues[0])] <= cases.transforms.fit_through:
        raise ValueError("Historical forecast issue must follow model/transform fitting")
    correlation = np.asarray(correlations["direct" if model.arm == "D0" else "residual"])
    factors, residual = cases.scenario_inputs(issues, names, correlation, count=count, seed=seed)
    prior = None
    if model.arm == "A4":
        if not hasattr(model, "fitted_prior_manifest"):
            raise ValueError("A4 inference requires its checkpointed fit-only prior")
        prior = torch.from_numpy(
            cases.frozen_prior(int(issues[0]), model.fitted_prior_manifest)[None]
        )
    state = model.encode(history, prior)
    paths = model.paths(state, factors, residual, lead=lead)[0].cpu().numpy().astype(float)
    supported = history.present[0].cpu().numpy().copy()
    return PanelForecast(
        paths,
        supported,
        [None if ok else "input_history_or_factor_support" for ok in supported],
        int(issues[0]),
        origin,
        lead,
        seed,
        model.arm,
        model_hash,
    )


def make_receipts(
    cases: CaseBook, forecast: PanelForecast, output: Path, *, security_id: str
) -> list[dict]:
    if security_id not in cases.asset_ids:
        raise ValueError("Security outside the frozen modeled population")
    n = cases.asset_ids.index(security_id)
    if not forecast.supported[n]:
        raise ValueError("Forecast unavailable: " + str(forecast.reasons[n]))
    p, clock = cases.features.panel, cases.clock
    issue, start = p.sessions[forecast.issue_index], p.sessions[forecast.origin_index]
    snapshot = cases.snapshot_hash(forecast.issue_index)
    terminal = np.cumprod(1 + forecast.paths[:, n], axis=-1) - 1
    buffer = io.BytesIO()
    np.save(buffer, forecast.paths, allow_pickle=False)
    binary = buffer.getvalue()
    scenario_hash = hashlib.sha256(binary).hexdigest()
    write_bytes(output / (scenario_hash + ".npy"), binary)
    write_json(
        output / "scenario_manifest.json",
        {
            "sha256": scenario_hash,
            "file": scenario_hash + ".npy",
            "shape": list(forecast.paths.shape),
            "security_ids": list(cases.asset_ids),
            "model_hash": forecast.model_hash,
            "scenario_seed": forecast.seed,
            "issue_at": clock.issue(issue),
            "snapshot_hash": snapshot,
            "shared_across_security_requests": True,
        },
        immutable=True,
    )
    result = []
    for horizon in (1, 5, 20):
        end = clock.shift(start, horizon)
        if int(issue[:4]) <= 2021 <= int(end[:4]):
            continue
        reference = (
            None
            if forecast.lead
            or p.available_at[forecast.origin_index, cases.features.asset_indices[n]]
            > cases.features.issue_times[forecast.issue_index]
            else float(p.prices[forecast.origin_index, cases.features.asset_indices[n], 3])
        )
        target_id = digest(
            {
                "security_id": security_id,
                "start": start,
                "end": end,
                "basis": "split_neutral_capital_per_original_share",
                "calendar": "XNYS",
            }
        )
        case = ForecastCase(
            security_id,
            issue,
            clock.issue(issue),
            start,
            end,
            clock.issue(end),
            horizon,
            forecast.lead,
            target_id,
            snapshot,
            reference,
            evidence=p.evidence,
        )
        lo, median, hi = np.quantile(terminal[:, horizon - 1], [0.1, 0.5, 0.9])
        receipt = ForecastReceipt(
            case,
            forecast.model_id,
            forecast.model_hash,
            forecast.seed,
            len(terminal),
            float(median),
            float(lo),
            float(hi),
            float((terminal[:, horizon - 1] > 0).mean()),
            calibration="raw_joint_scenarios_display_overlay_separate",
        ).to_dict()
        write_json(output / (receipt["receipt_id"] + ".json"), receipt, immutable=True)
        result.append(receipt)
    # Actual creation time is outside the deterministic historical-case identity.
    creation = output / "creation_provenance.json"
    if not creation.exists():
        write_json(
            creation,
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "evidence": p.evidence,
                "historical_issue_times_are_information_cutoffs": True,
                "prospectively_issued": p.evidence == "prospective",
                "scope": "synthetic replay"
                if p.evidence == "synthetic_fixture"
                else "retrospective historical replay",
            },
            immutable=True,
        )
    return result
