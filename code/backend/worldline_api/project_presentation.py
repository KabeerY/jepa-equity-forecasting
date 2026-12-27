"""Small, current-project views over recorded evidence. No ingestion on GET."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from .display_weights import load_display_weights
from .market_view import market_quotes, market_history, forecast_roster


def saved_forecasts(settings, roster):
    """Find real saved records for this source; never register or score a trial."""
    candidates = {}
    allowed = set(roster["tickers"])
    for path in (settings.data_dir / "runtime/serving/receipts").glob("*.json"):
        try:
            if str(UUID(path.stem)) != path.stem:
                continue
            receipt = json.loads(path.read_text())
            alias = receipt["model_alias"]
            if (alias not in ("jepa", "pca", "hybrid") or receipt["receipt_id"] != path.stem
                    or receipt["as_of"] != roster["as_of"]
                    or receipt["source_version"] != roster["source_version"]):
                continue
            records = {row["ticker"]: row for row in receipt["forecasts"]
                       if row.get("status") == "forecast_available" and row.get("ticker") in allowed}
            if not records:
                continue
            rank = (len(records), receipt["issued_at"])
            if alias not in candidates or rank > candidates[alias][0]:
                candidates[alias] = (rank, receipt, records)
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            continue
    references = {alias: {"receipt_id": value[1]["receipt_id"], "issued_at": value[1]["issued_at"]}
                  for alias, value in candidates.items()}
    alias = next((name for name in ("hybrid", "jepa", "pca") if name in candidates), None)
    example = None
    if alias is not None:
        _, receipt, records = candidates[alias]
        ticker = "AAPL" if "AAPL" in records else next(iter(records))
        example = {"ticker": ticker, "receipt_id": receipt["receipt_id"],
                   "record": records[ticker], "model": alias}
    return references, example


def presentation_router(settings):
    router = APIRouter(prefix="/api/v1", tags=["Project presentation"])

    @router.get("/project/summary")
    def overview():
        companies, example, references, errors, excluded = [], None, {}, [], {}
        source_date = source_version = None
        counts = {"supported": None, "requested": None, "excluded": None, "as_of": None}
        try:
            roster = forecast_roster(settings)
            names = roster["tickers"]
            info_path = settings.processed_dir / "universe_current.parquet"
            info = pd.read_parquet(info_path).set_index("ticker").to_dict("index") if info_path.exists() else {}
            weights = load_display_weights(settings)
            weight_map = {r["ticker"]: r for r in weights.get("items", [])}
            for name in names:
                companies.append({"ticker": name, "company": info.get(name, {}).get("company", name),
                                  "sector": info.get(name, {}).get("sector", ""),
                                  "index_weight": weight_map.get(name, {}).get("weight")})
            companies.sort(key=lambda x: (x["index_weight"] is None, -(x["index_weight"] or 0), x["ticker"]))
            excluded = roster["excluded"]
            source_date, source_version = roster["as_of"], roster["source_version"]
            counts = {"supported": len(names), "requested": roster["requested"],
                      "excluded": len(excluded), "as_of": source_date}
            references, example = saved_forecasts(settings, roster)
        except (ValueError, KeyError, OSError, IndexError) as error:
            errors.append({"origin": "admitted_source", "reason": str(error)})
        catalog_path = settings.project_root / "experiments/studies.json"
        catalog = json.loads(catalog_path.read_text()) if catalog_path.exists() else {"studies": []}
        return {"coverage": counts, "companies": companies, "example": example,
                "qualified_source_date": source_date, "source_version": source_version,
                "receipts": references, "stages": len(catalog["studies"]), "excluded": excluded,
                "model": {"history_sessions": 252, "patch_sessions": 6, "tokens": 42,
                          "width": 128, "attention_blocks": 2, "attention_heads": 4,
                          "encoder_parameters": 441472, "online_parameters": 706966,
                          "horizons": [1, 5, 20], "mixture_components": 2,
                          "feature_groups": [{"key": "stock", "label": "Company prices & activity", "count": 12},
                                             {"key": "context", "label": "Market context", "count": 8},
                                             {"key": "facts", "label": "Dated company financials", "count": 8},
                                             {"key": "prior", "label": "Past risk & exposures", "count": 13}]},
                "errors": errors}

    @router.get("/market/quotes")
    def quotes():
        try:
            return market_quotes(settings, overview()["companies"])
        except (ValueError, KeyError, OSError) as error:
            raise HTTPException(503, str(error)) from error

    @router.get("/market/history/{ticker}")
    def history(ticker: str, limit: int = Query(default=252, ge=20, le=1260)):
        try:
            return market_history(settings, ticker.upper().replace(".", "-"), overview()["companies"], limit)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error
        except (ValueError, OSError) as error:
            raise HTTPException(503, str(error)) from error

    def catalog():
        path = settings.project_root / "experiments/studies.json"
        if not path.exists():
            return []
        studies = json.loads(path.read_text())["studies"]
        display_path = settings.project_root / "config/dashboard_experiments.json"
        display = {r["id"]: r for r in json.loads(display_path.read_text())["items"]} if display_path.exists() else {}
        defaults = {"phase": "Other recorded stages", "architecture": ["See recorded method"],
                    "data": "See the original study record", "finding": "See the recorded findings and limits",
                    "compute": "Not specified in the retained summary", "duration": "Wall time not recorded in the summary"}
        return [{**defaults, "question": row["title"], **row, **display.get(row["id"], {})} for row in studies]

    @router.get("/project/experiments")
    def experiments():
        return {"items": [{k: v for k, v in row.items() if k != "narrative"} for row in catalog()]}

    @router.get("/project/experiments/{study_id}")
    def experiment(study_id: str):
        row = next((row for row in catalog() if row["id"] == study_id), None)
        if row is None:
            raise HTTPException(404, "Recorded experiment not found")
        return row

    return router
