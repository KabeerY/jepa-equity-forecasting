"""Immutable panel rows, identical single/all projections, and separate matured actuals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..response_v2.schema import digest
from .forecast import issue
from .training import save_json


def array_digest(values):
    result = {}
    for key, value in sorted(values.items()):
        a = np.ascontiguousarray(value)
        result[key] = {
            "dtype": str(a.dtype),
            "shape": list(a.shape),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        }
    return digest(result)


def build_panel(
    data, model, origin, output, *, model_hash, lead=0, count=512, seed=61113071, calibration=None
):
    prediction = issue(data, model, origin, lead, count=count, seed=seed)
    h = data.features(origin, lead)
    effective = data.sessions[int(origin) - lead]
    contract = {
        "data_hash": data.version_hash,
        "model_hash": model_hash,
        "input_hash": array_digest(h),
        "effective_issue": effective,
        "issue_time": data.clock.issue(effective),
        "lead": lead,
        "target_start": data.sessions[int(origin)],
        "scenario_seed": seed,
        "scenario_count": count,
        "scenario_mode": "historical",
        "asset_order": list(data.asset_ids),
        "calibration": calibration or {"status": "raw; no display calibration applied"},
    }
    panel_id = digest(contract)
    rows = []
    for j, (security, issuer) in enumerate(zip(data.asset_ids, data.issuer_ids, strict=True)):
        eligible = bool(prediction["present"][j])
        values = prediction["terminal"][:, j]
        lo, med, hi = np.quantile(values, [0.1, 0.5, 0.9], axis=0)
        # Lagged source price cannot establish close(t): show capital returns, not invented dollars.
        outcomes = (
            [
                {
                    "sessions": horizon,
                    "end": data.sessions[origin + horizon],
                    "median_return": float(med[k]),
                    "return80": [float(lo[k]), float(hi[k])],
                    "probability_positive": float((values[:, k] > 0).mean()),
                }
                for k, horizon in enumerate((1, 5, 20))
            ]
            if eligible
            else []
        )
        row = {
            "panel_id": panel_id,
            "security_id": security,
            "issuer_id": issuer,
            "eligible": eligible,
            "unsupported_reason": None if eligible else "no admitted active quote",
            "conditional_beta": prediction["state"]["beta"][j].tolist(),
            "daily_residual_scale": float(prediction["state"]["scale"][j]),
            "exposure_observations": int(h["counts"][j]),
            "filing_observed": h["facts_observed"][j].tolist(),
            "filing_age_calendar_days": h["facts_age"][j].tolist(),
            "filing_evidence": data.factbook.at_issue(origin - lead)[3][j],
            "outcomes": outcomes,
            "change_status": "not adjudicated; forecast is not economic-change evidence",
            "basis": "provider-aware capital returns; final-vintage lag assumption",
            "maturity_status": "issued forecast; actuals attached separately",
        }
        rows.append(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    encoded = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    path = output / "rows.jsonl"
    if path.exists() and path.read_text() != encoded:
        raise ValueError("Immutable forecast rows differ")
    path.write_text(encoded)
    save_json(
        output / "panel.json",
        {
            "panel_id": panel_id,
            "contract": contract,
            "rows_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "requested": len(rows),
            "eligible": sum(r["eligible"] for r in rows),
        },
    )
    np.savez_compressed(output / "samples.npz", terminal=prediction["terminal"])
    return panel_id


def read_rows(output, requested=None):
    """Return the original serialized bytes, never recompute a requested subset's law."""
    lines = (Path(output) / "rows.jsonl").read_text().splitlines(keepends=True)
    return [
        line for line in lines if requested is None or json.loads(line)["security_id"] in requested
    ]


def attach_actuals(data, origin, output):
    output = Path(output)
    manifest = json.loads((output / "panel.json").read_text())
    labels = data.labels([origin], training=False)
    rows = []
    for j, security in enumerate(data.asset_ids):
        rows.append(
            {
                "security_id": security,
                "panel_id": manifest["panel_id"],
                "returns": [
                    float(labels["returns"][0, j, k]) if labels["horizon_valid"][0, j, k] else None
                    for k in range(3)
                ],
                "horizon_valid": labels["horizon_valid"][0, j].tolist(),
                "available_at_ns": [
                    int(v) if valid else None
                    for v, valid in zip(
                        labels["available_at"][0, j], labels["horizon_valid"][0, j], strict=True
                    )
                ],
            }
        )
    save_json(
        output / "matured_actuals.json",
        {"issued_rows_sha256": manifest["rows_sha256"], "rows": rows},
    )
