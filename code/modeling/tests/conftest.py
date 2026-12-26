from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from worldline_models.ontology import FeatureOntology


@pytest.fixture
def stock_ontology() -> FeatureOntology:
    names = (
        "log_return_1d",
        "log_return_5d",
        "realized_volatility_20d",
        "fund_log_assets",
        "fund_net_margin",
        "split_event_flag",
    )
    families = (
        "price_momentum",
        "price_momentum",
        "volatility",
        "fundamentals",
        "fundamentals",
        "corporate_actions",
    )
    return FeatureOntology(
        domain="stock",
        names=names,
        families=families,
        family_to_indices={
            "price_momentum": (0, 1),
            "volatility": (2,),
            "fundamentals": (3, 4),
            "corporate_actions": (5,),
        },
        lineage_to_indices={
            "price_momentum:log_return": (0, 1),
            "volatility:realized_volatility": (2,),
            "fundamentals:fund_log_assets": (3,),
            "fundamentals:fund_net_margin": (4,),
            "corporate_actions:split_event_flag": (5,),
        },
    )


@pytest.fixture
def context_ontology() -> FeatureOntology:
    names = (
        "spy_log_return_1d",
        "vix_log_level",
        "treasury_2y",
        "event_present",
        "event_mp1",
        "panel_breadth_positive",
    )
    families = (
        "broad_market",
        "volatility_context",
        "macro_context",
        "event_impulse",
        "event_impulse",
        "prototype_cross_section",
    )
    return FeatureOntology(
        domain="context",
        names=names,
        families=families,
        family_to_indices={
            "broad_market": (0,),
            "volatility_context": (1,),
            "macro_context": (2,),
            "event_impulse": (3, 4),
            "prototype_cross_section": (5,),
        },
        lineage_to_indices={
            "broad_market:spy_log_return": (0,),
            "volatility_context:vix_log_level": (1,),
            "macro_context:treasury_2y": (2,),
            "event_impulse:event": (3, 4),
            "prototype_cross_section:panel_breadth_positive": (5,),
        },
    )


@pytest.fixture
def source():
    root = Path(__file__).resolve().parents[3]
    config = json.loads((root / "config/modeling/forecast_revision_v1.json").read_text())
    sessions = xcals.get_calendar("XNYS", start="2009-01-01", end="2011-01-01").sessions[:390]
    sessions = sessions.tz_localize(None)
    config.update({"history_sessions": 8, "snapshot_cutoff": str(sessions[-1].date())})
    boundaries = [0, 180, 260, 320, 390]
    config["splits"] = {
        name: [str(sessions[a].date()), str(sessions[b - 1].date())]
        for name, a, b in zip(
            ["fit", "selection", "calibration", "diagnostic"],
            boundaries[:-1],
            boundaries[1:],
            strict=True,
        )
    }
    config["baseline"].update(
        {
            "summary_windows": [1, 5],
            "pca_components": 4,
            "ridge_penalty_per_sample": [0.1],
            "bootstrap_repetitions": 30,
            "bootstrap_blocks_sessions": [5, 10],
            "models": [
                "ewma",
                "factor_ewma",
                "summary_initial",
                "summary_updated",
                "summary_interaction",
                "summary_shuffled",
                "pca_initial",
                "raw_initial",
            ],
        }
    )
    rng = np.random.default_rng(8)
    assets = config["target_assets"] + config["update_assets"]
    common = rng.normal(0, 0.003, size=len(sessions))
    frames = []
    for asset in assets:
        price = 100 * np.exp(np.cumsum(common + rng.normal(0, 0.007, len(sessions))))
        frames.append(pd.DataFrame({"ticker": asset, "date": sessions, "adj_close": price}))
    return pd.concat(frames, ignore_index=True), config, sessions
