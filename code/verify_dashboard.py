"""Exercise final-model HTTP contracts on one shared admitted snapshot."""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/dashboard_delivery_2026-11-18/verification.json"


def main():
    checks = []
    with httpx.Client(base_url="http://127.0.0.1:8000/api/v1/forecasts", timeout=60) as client:
        inventory = client.get("/models").json()

        def run(route, payload, *, failure=False):
            response = client.post(route, json=payload)
            response.raise_for_status()
            job = response.json()
            end = time.monotonic() + 90
            while job["status"] in ("queued", "running") and time.monotonic() < end:
                time.sleep(.25)
                response = client.get("/jobs/" + job["id"])
                response.raise_for_status()
                job = response.json()
            if failure:
                assert job["status"] == "failed", job
                return job
            assert job["status"] == "completed", job
            response = client.get("/receipts/" + job["id"])
            response.raise_for_status()
            return response.json()

        for alias in ("hybrid", "jepa", "pca"):
            request = {"model": alias, "ticker": "WFC", "refresh": False}
            single = run("/predict-one", request)
            all_names = run("/predict-all", request)
            a = single["forecasts"][0]
            b = next(r for r in all_names["forecasts"] if r["ticker"] == "WFC")
            assert a["status"] == b["status"] == "forecast_available"
            maximum = 0.
            for fa, fb in zip(a["marginal_forecasts"], b["marginal_forecasts"], strict=True):
                for summary in ("raw", "calibrated"):
                    for key, va in fa[summary].items():
                        vb = fb[summary][key]
                        np.testing.assert_allclose(va, vb, atol=2e-7, rtol=2e-6)
                        maximum = max(maximum, abs(va-vb))
            assert a["source_version"] == b["source_version"]
            assert len(all_names["forecasts"]) == len(inventory["symbols"]) == 503
            assert all_names["eligible"] + all_names["unsupported"] == 503
            checks.append({"check":"one_all_parity","model":alias,"as_of":a["as_of"],
                "eligible":all_names["eligible"],"unsupported":all_names["unsupported"],
                "maximum_summary_difference":maximum,"single_receipt":single["receipt_id"],"all_receipt":all_names["receipt_id"]})
            print(alias, "one/all parity", all_names["eligible"], "/503", flush=True)

        unsupported = run("/predict-one", {"model":"hybrid","ticker":"NOTREAL","refresh":False})
        assert unsupported["forecasts"][0]["status"] == "unsupported"
        assert unsupported["forecasts"][0]["reason"] == "unknown_symbol"
        checks.append({"check":"unknown_symbol_no_fabricated_prediction","passed":True})
        rejected = run("/predict-one", {"model":"hybrid","ticker":"WFC","as_of":"2026-08-24","refresh":False}, failure=True)
        assert "fitted_mean_wrapper_unavailable_at_issue" in rejected["error"]
        raw = run("/predict-one", {"model":"jepa","ticker":"WFC","as_of":"2026-08-24","refresh":False})
        assert all("calibrated" not in h for h in raw["forecasts"][0]["marginal_forecasts"])
        checks.append({"check":"past_issue_withholds_later_calibration_and_wrapper","passed":True})
        support = json.loads((ROOT/"artifacts/research/worldline_final_corrected_2026-11-17_v2/delivery/models/jepa_source_v2/scenario_support.json").read_text())
        conditional = run("/predict-one", {"model":"jepa","ticker":"WFC","refresh":False,
            "scenario":{"horizon_sessions":20,"standardized_query":support["center"]}})
        assert conditional["forecasts"][0]["conditional_response"]["horizon_sessions"] == 20
        rejected = run("/predict-one", {"model":"jepa","ticker":"WFC","refresh":False,
            "scenario":{"horizon_sessions":5,"standardized_query":support["center"]}},failure=True)
        assert "conditional_head_supervised_only_at_20_sessions" in rejected["error"]
        checks.append({"check":"conditional_head_20_only_and_supported_query","passed":True})
        for payload in ({"ticker":"WFC"},{"model":"pick_best","ticker":"WFC"},{"model":"hybrid"}):
            assert client.post("/predict-one",json=payload).status_code == 422
        checks.append({"check":"explicit_model_and_ticker_required","passed":True})
        before = client.get("/receipts/" + single["receipt_id"]).content
        assert before == client.get("/receipts/" + single["receipt_id"]).content
        checks.append({"check":"receipt_read_is_stable","passed":True})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps({"checked_at":datetime.now(UTC).isoformat(),"passed":True,
        "checks":checks,"optimizer_updates":0,"neural_weights_changed":False,
        "scope":"Serving correctness checks, not a new predictive-performance evaluation"},indent=2))
    print("Saved",OUT)


if __name__ == "__main__":
    main()
