"""Seeded synthetic raw prices for the exact financial feature/training interfaces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import write_json
from .features import FeaturePanel, PricePanel, compile_features, panel_from_frame
from .schema import digest
from .windows import SessionClock


def fixture_frame(
    *,
    seed: int = 61112021,
    assets: int = 32,
    start: str = "2012-01-03",
    end: str = "2024-12-31",
) -> tuple[pd.DataFrame, dict]:
    clock = SessionClock()
    days = tuple(day for day in clock.span(start, end) if day[:4] != "2021")
    asset_ids = tuple(f"FIXTURE_ASSET_{n:03d}" for n in range(assets))
    factor_ids = tuple("FIXTURE_PROXY_" + name for name in ("SPY", "TLT", "HYG", "LQD"))
    names = (*asset_ids, *factor_ids)
    issuers = tuple(f"FIXTURE_ISSUER_{n:03d}" for n in range(assets)) + ("FIXTURE_FUND",) * 4
    rng = np.random.default_rng(seed)
    shape = np.full((3, 3), 0.25)
    np.fill_diagonal(shape, 1)
    factors = rng.standard_normal((len(days), 3)) @ np.linalg.cholesky(shape).T
    beta = rng.normal(0, 0.4, (assets, 3))
    eps = rng.standard_t(7, (len(days), assets)) * np.sqrt(5 / 7)
    returns = (factors @ beta.T + 0.5 * eps) * 0.01
    credit_base = rng.normal(0, 0.003, len(days))
    proxy_returns = np.column_stack(
        [
            factors[:, 0] * 0.01,
            factors[:, 1] * 0.01,
            credit_base + factors[:, 2] * 0.01,
            credit_base,
        ]
    )
    returns = np.maximum(np.column_stack([returns, proxy_returns]), -0.95)
    close = 100 * np.cumprod(1 + returns, axis=0)
    prior = np.concatenate([np.full((1, len(names)), 100.0), close[:-1]])
    opening = prior * (1 + 0.25 * returns)
    spread = rng.uniform(0.0005, 0.003, close.shape)
    high = np.maximum(opening, close) * (1 + spread)
    low = np.minimum(opening, close) * (1 - spread)
    volume = rng.lognormal(np.log(1e6), 0.25, close.shape)
    times = [
        (pd.Timestamp(clock.close(day)) + pd.Timedelta(minutes=30)).isoformat() for day in days
    ]
    rows = {
        "session": np.repeat(days, len(names)),
        "security_id": np.tile(names, len(days)),
        "issuer_id": np.tile(issuers, len(days)),
        "open": opening.ravel(),
        "high": high.ravel(),
        "low": low.ravel(),
        "close": close.ravel(),
        "volume": volume.ravel(),
        "split_ratio": np.ones(close.size),
        "available_at": np.repeat(times, len(names)),
        "evidence": "synthetic_fixture",
        "price_basis": "as_traded_unadjusted",
    }
    heldout = tuple(
        issuer
        for issuer in issuers[:assets]
        if int(hashlib.sha256(issuer.encode()).hexdigest(), 16) % 5 == 0
    )
    metadata = {
        "schema_version": "response_v2_fixture_prices_v1",
        "evidence": "synthetic_fixture",
        "seed": seed,
        "asset_ids": list(asset_ids),
        "factor_ids": list(factor_ids),
        "issuer_ids": list(issuers),
        "heldout_issuer_ids": list(heldout),
        "formation_session": "2013-11-15",
        "start": start,
        "end": end,
        "reserved_years": [2021],
        "quote_availability": "simulated session close plus 30 minutes",
        "purpose": "Engineering/capability only; not historical stock observations",
        "generator_limits": "Daily returns floored at -0.95 solely to keep fixture OHLC positive",
    }
    return pd.DataFrame(rows), metadata


def prepare_fixture(output: Path, **kwargs) -> dict:
    """Reuse immutable generated inputs; no unqualified financial fallback exists."""
    path = output / "fixture_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        raw = output / manifest["prices_file"]
        if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest["prices_sha256"]:
            raise ValueError("Existing generated price fixture was modified")
        return manifest
    frame, manifest = fixture_frame(**kwargs)
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "fixture_prices.parquet"
    if raw.exists():
        raise ValueError("Unmanifested fixture prices already exist")
    frame.to_parquet(raw, index=False)
    manifest.update(
        prices_file=raw.name, prices_sha256=hashlib.sha256(raw.read_bytes()).hexdigest()
    )
    manifest["manifest_hash"] = digest(manifest)
    write_json(path, manifest, immutable=True)
    return manifest


def load_fixture(path: Path) -> tuple[PricePanel, FeaturePanel, np.ndarray, dict]:
    manifest = json.loads(path.read_text())
    recorded_hash = manifest["manifest_hash"]
    if digest({k: v for k, v in manifest.items() if k != "manifest_hash"}) != recorded_hash:
        raise ValueError("Fixture manifest content changed")
    if manifest["evidence"] != "synthetic_fixture":
        raise ValueError("A generated fixture cannot qualify financial data")
    names = tuple(manifest["asset_ids"] + manifest["factor_ids"])
    if any(not name.startswith("FIXTURE_") for name in names):
        raise ValueError("Real security IDs cannot enter the generated-data route")
    raw = path.parent / manifest["prices_file"]
    if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest["prices_sha256"]:
        raise ValueError("Generated fixture prices differ from their manifest")
    frame = pd.read_parquet(
        raw, filters=[[("session", "<", "2021-01-01")], [("session", ">=", "2022-01-01")]]
    )
    clock = SessionClock()
    panel = panel_from_frame(
        frame, names, tuple(manifest["issuer_ids"]), clock, evidence="synthetic_fixture"
    )
    fit = np.asarray(
        [
            issuer not in manifest["heldout_issuer_ids"]
            for issuer in panel.issuer_ids[: len(manifest["asset_ids"])]
        ]
    )
    features = compile_features(
        panel, tuple(manifest["asset_ids"]), tuple(manifest["factor_ids"]), fit, clock
    )
    return panel, features, fit, manifest
