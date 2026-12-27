"""Local demo adapter over the sealed, explicitly selected final forecasters."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd
import exchange_calendars as xcals
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .serving_refresh import RELEASE, ROOT, RUNTIME, base_input, digest, latest_issue_session, save
from .display_weights import load_display_weights
from .settings import get_settings


def now():
    return datetime.now(UTC).isoformat()


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Literal["hybrid", "jepa", "pca"]
    ticker: str | None = Field(default=None, min_length=1, max_length=12, pattern=r"^[A-Za-z0-9.\-^]+$")
    refresh: bool = True
    as_of: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    scenario: dict | None = None


class ForecastDemo:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worldline-serving")
        self.lock = threading.Lock()
        self.jobs = {}
        self.models = {}
        self.registry = json.loads((RELEASE / "registry.json").read_text())
        self.parent = json.loads((base_input()/"source.json").read_text())
        self.active = None
        RUNTIME.mkdir(parents=True, exist_ok=True)

    def current_source(self):
        path = RUNTIME/"refresh_result.json"
        if path.exists():
            result = json.loads(path.read_text())
            candidate = Path(result.get("source", ""))
            if (candidate==base_input() or candidate.is_relative_to(RUNTIME)) and (candidate/"source.json").exists():
                return candidate, result
            return base_input(), result
        return base_input(), {"status":"not_checked","as_of":self.parent["sessions"][-1]}

    def inventory(self):
        source, refresh = self.current_source()
        source_meta = json.loads((source/"source.json").read_text())
        latest_path = RUNTIME / "latest_receipt.json"
        latest = json.loads(latest_path.read_text()) if latest_path.exists() else {}
        latest_id = latest.get("receipt_id")
        latest_as_of = None
        if latest_id:
            receipt_path = RUNTIME / "receipts" / (str(uuid.UUID(latest_id)) + ".json")
            if receipt_path.exists():
                latest_as_of = json.loads(receipt_path.read_text()).get("as_of")
        universe = pd.read_parquet(ROOT/"data/processed/universe_current.parquet")
        info = universe.set_index("ticker").to_dict("index")
        weights = load_display_weights(get_settings())
        weight_map = {item["ticker"]: item for item in weights["items"]}
        symbols = [{"ticker": name, "company": str(info.get(name, {}).get("company", name)),
                    "sector": str(info.get(name, {}).get("sector", "Unclassified")),
                    "index_weight": weight_map.get(name, {}).get("weight"),
                    "index_rank": weight_map.get(name, {}).get("rank")}
                   for name in self.parent["tickers"]]
        symbols.sort(key=lambda item: (item["index_weight"] is None,
                                      -(item["index_weight"] or 0), item["ticker"]))
        weight_metadata = {key: value for key, value in weights.items() if key != "items"}
        weight_metadata["matched_symbols"] = sum(item["index_weight"] is not None for item in symbols)
        models = []
        for alias, model_id in self.registry["aliases"].items():
            folder = RELEASE/self.registry["models"][model_id]
            meta = json.loads((folder/"manifest.json").read_text())
            models.append({"alias":alias,"model_id":model_id,"kind":meta["model_kind"],
                "label":{"hybrid":"JEPA + PCA · calibrated hybrid","jepa":"MARKET JEPA · neural model","pca":"PCA-ridge · reference"}[alias],
                "parameter_cutoff":meta["parameter_cutoff"]})
        return {"models":models,"source_end":source_meta["sessions"][-1],"target_session":latest_issue_session(),
            "latest_receipt_id":latest_id,"latest_receipt_as_of":latest_as_of,
            "refresh":refresh,"symbols":symbols,"index_weights":weight_metadata,
            "marginal_horizons":[1,5,20],"conditional_horizons":[20],"training_on_request":False,
            "monitor_qualification":False,"fundamentals":"Dated August cache; availability ages and staleness masks are retained"}

    def update(self, job, **values):
        with self.lock:
            job.update(values, updated_at=now())
            save(RUNTIME/"jobs"/(job["id"]+".json"), job)

    def start(self, request, mode):
        with self.lock:
            if self.active and self.jobs[self.active]["status"] in ("queued","running"):
                raise HTTPException(409, "A forecast run is already active. Wait for it to finish.")
            job = {"id":str(uuid.uuid4()),"status":"queued","mode":mode,"progress":0,
                   "stage":"queued","message":"Preparing the selected frozen model", "created_at":now(),
                   "updated_at":now(),"request":request.model_dump(),"error":None,"result":None}
            self.jobs[job["id"]] = job
            self.active = job["id"]
        self.executor.submit(self.run, job)
        return copy.deepcopy(job)

    def refresh(self, job):
        _, previous = self.current_source()
        checked = previous.get("checked_at")
        if checked:
            age = datetime.now(UTC)-datetime.fromisoformat(checked)
            if age < timedelta(minutes=5) and previous.get("target")==latest_issue_session():
                return
        self.update(job, stage="refresh",progress=5,message="Checking free sources for the latest completed session")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(str(ROOT/p) for p in ("code/backend","code/research","code/modeling"))
        with (RUNTIME/"refresh.log").open("a") as log:
            try:
                subprocess.run([sys.executable,"-B","-m","worldline_api.serving_refresh"],cwd=ROOT,
                    env=env,stdout=log,stderr=log,timeout=300,check=False)
            except subprocess.TimeoutExpired:
                admitted = json.loads((RUNTIME/"latest_admitted.json").read_text()) if (RUNTIME/"latest_admitted.json").exists() else {"source":str(base_input()),"as_of":self.parent["sessions"][-1]}
                save(RUNTIME/"refresh_result.json",{"status":"fallback",**admitted,
                     "target":latest_issue_session(),"checked_at":now(),
                     "reason":"Free-source refresh exceeded its five-minute limit; using the last admitted dated snapshot"})

    def load(self, alias, source):
        model_id = self.registry["aliases"][alias]
        folder = RELEASE/self.registry["models"][model_id]
        app = folder/"app"
        if str(app) not in sys.path:
            sys.path.insert(0,str(app))
        from worldline_final_corrections.inference import Forecaster
        from worldline_final_build.inputs import InputSnapshot
        if alias not in self.models:
            self.models[alias] = Forecaster(folder)
        model = self.models[alias]
        meta = json.loads((folder/"manifest.json").read_text())
        if source != base_input():
            qualification = json.loads((source.parent/"qualification.json").read_text())
            for name, expected in qualification["files"].items():
                if digest(source/name) != expected:
                    raise ValueError("Runtime input integrity check failed")
        model.base.source = InputSnapshot(source,model.base.normal)
        if model.pca is not None:
            model.pca.source = InputSnapshot(source,model.pca.normal)
        model.source = model.base.source
        model.meta = meta
        model.meta["source_version"] = model.source.meta["source_version"]
        if source != base_input():
            model.meta["model_id"] = model_id+"__"+digest(source/"source.json")[:10]
        return model

    def run(self, job):
        try:
            request = job["request"]
            self.update(job,status="running",progress=2,stage="prepare")
            if request["refresh"] and not request["as_of"]:
                self.refresh(job)
            source, refresh = self.current_source()
            self.update(job,stage="load",progress=72,message="Verifying frozen weights and admitted inputs")
            model = self.load(request["model"],source)
            self.update(job,stage="predict",progress=83,message="Running the selected saved model; no training")
            ticker = (request["ticker"] or "").strip().upper().replace(".","-")
            records = model.predict(request["as_of"],None if job["mode"]=="all" else [ticker],request["scenario"])
            generated = now()
            for record in records:
                record["issued_at"] = generated
                record["serving_mode"] = "latest_admitted_close" if record["as_of"]==latest_issue_session() else "dated_snapshot_replay"
            valid = [x for x in records if x["status"]=="forecast_available"]
            receipt_id = job["id"]
            result = {"receipt_id":receipt_id,"issued_at":generated,"model_alias":request["model"],
                "trained_model_id":self.registry["aliases"][request["model"]],"model_id":model.meta["model_id"],
                "source_version":model.meta["source_version"],"as_of":records[0]["as_of"] if records else None,
                "requested":len(records),"eligible":len(valid),"unsupported":len(records)-len(valid),
                "refresh":refresh,"forecasts":records,"training_on_request":False,
                "monitor_qualification":False,"scope":"Research demonstration; separate marginal distributions, not joint paths or nominal USD targets"}
            destination = RUNTIME/"receipts"/(receipt_id+".json")
            destination.parent.mkdir(exist_ok=True)
            with destination.open("x") as stream:
                json.dump(result,stream,indent=2,allow_nan=False)
            save(RUNTIME/"latest_receipt.json",{"receipt_id":receipt_id,"issued_at":generated})
            self.update(job,status="completed",progress=100,stage="complete",
                        message=f"Saved {len(valid)} forecasts and {len(records)-len(valid)} explicit unsupported records",
                        result={k:v for k,v in result.items() if k!="forecasts"})
        except Exception as exc:
            self.update(job,status="failed",stage="failed",message="Forecast run failed",error=str(exc))

    def get(self, job_id):
        with self.lock:
            value = copy.deepcopy(self.jobs.get(job_id))
        if not value:
            path = RUNTIME/"jobs"/(job_id+".json")
            value = json.loads(path.read_text()) if path.exists() else None
        if value and value["stage"]=="refresh" and (RUNTIME/"refresh_progress.json").exists():
            progress = json.loads((RUNTIME/"refresh_progress.json").read_text())
            value["progress"] = progress.get("progress",value["progress"])
            value["message"] = progress.get("message",value["message"])
        return value


def forecast_router():
    router = APIRouter(prefix="/api/v1/forecasts",tags=["Final model demonstration"])
    demo = None
    initialization_lock = threading.Lock()

    def get_demo():
        nonlocal demo
        with initialization_lock:
            if demo is None:
                try:
                    demo = ForecastDemo()
                except FileNotFoundError as error:
                    raise HTTPException(503, "Saved forecasting assets are not installed. See docs/guides/GETTING_STARTED.md; no model is trained automatically.") from error
        return demo

    @router.get("/models")
    def models():
        return get_demo().inventory()

    @router.get("/demo-receipt")
    def saved_demo():
        """Open one pinned, real receipt without refreshing or running a model."""
        pointer = RUNTIME / "demo_receipt.json"
        if not pointer.exists():
            raise HTTPException(404, "No saved demo is installed. Open an existing forecast or run a company forecast.")
        try:
            reference = json.loads(pointer.read_text())
            receipt_id = str(uuid.UUID(reference["receipt_id"]))
            path = RUNTIME / "receipts" / (receipt_id + ".json")
            if digest(path) != reference["sha256"]:
                raise ValueError("Receipt hash mismatch")
            payload = json.loads(path.read_text())
            if payload["receipt_id"] != receipt_id or not any(
                row["ticker"] == reference["ticker"] and row["status"] == "forecast_available"
                for row in payload["forecasts"]
            ):
                raise ValueError("The pinned company has no saved forecast")
            return payload
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(409, "The saved demo could not be verified. Its original receipt is required.") from error

    @router.get("/session-clock/{session}")
    def session_clock(session: date):
        """Calendar metadata only; account for NYSE half-days and DST."""
        calendar = xcals.get_calendar("XNYS")
        label = session.isoformat()
        try:
            if not calendar.is_session(label):
                raise HTTPException(404, "This date is not a NYSE session")
            close = calendar.session_close(label)
        except ValueError as error:
            raise HTTPException(404, "This date is outside the installed NYSE calendar") from error
        return {"session": label, "close_at": close.isoformat(), "calendar": "XNYS"}

    @router.post("/predict-one",status_code=202)
    def one(request:ForecastRequest):
        if not request.ticker:
            raise HTTPException(422,"An explicit company ticker is required")
        return get_demo().start(request,"one")

    @router.post("/predict-all",status_code=202)
    def all_names(request:ForecastRequest):
        return get_demo().start(request,"all")

    @router.get("/jobs/{job_id}")
    def job_status(job_id:uuid.UUID):
        job = get_demo().get(str(job_id))
        if not job:raise HTTPException(404,"Forecast job not found")
        return job

    @router.get("/receipts/{receipt_id}")
    def receipt(receipt_id:uuid.UUID):
        path = RUNTIME/"receipts"/(str(receipt_id)+".json")
        if not path.exists():raise HTTPException(404,"Forecast receipt not found")
        return json.loads(path.read_text())

    @router.get("/receipts/{receipt_id}/inputs/{ticker}")
    def model_inputs(receipt_id:uuid.UUID, ticker:str):
        from .input_inspection import inspect_saved_inputs
        path = RUNTIME/"receipts"/(str(receipt_id)+".json")
        if not path.exists():raise HTTPException(404,"Forecast receipt not found")
        try:
            return inspect_saved_inputs(json.loads(path.read_text()),ticker)
        except KeyError as error:
            raise HTTPException(404,str(error)) from error
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(409,str(error)) from error

    return router
