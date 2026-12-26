"""Choose historical examples by source clocks, never by forecast success."""

from __future__ import annotations

import numpy as np

from information_expansion.controls import read_samples

from .common import RUN, read, save, sha
from .replay import HistoricalPredictor, build_bundle


def main():
    bundle = build_bundle()
    predictor = HistoricalPredictor(bundle)
    view = predictor.view
    data = read_samples("broad", "development")
    wfc = view.meta["tickers"].index("WFC")
    rows = np.flatnonzero(data["asset"] == wfc)
    assert len(rows) > 2
    ordinary = int(data["issue"][rows[0]])
    recent = int(data["issue"][rows[-1]])
    events = read(view.path / "fact_evidence.json")
    date_index = {str(d): i for i, d in enumerate(view.sessions)}
    permitted_fields = view.meta["fact_fields"][
        : 4 if predictor.meta["mode"] == "C" else 8
    ]
    candidate = []
    for index, event in enumerate(events):
        if (
            event["cik"] != str(view.ciks[wfc])
            or event["field"] not in permitted_fields
        ):
            continue
        issue = date_index.get(event["available_session"])
        if issue is None or not (data["issue"][rows] == issue).any():
            continue
        k = view.meta["fact_fields"].index(event["field"])
        if int(view.arrays["facts_evidence_index"][issue, wfc, k]) != index:
            continue
        if not np.isfinite(view.arrays["facts"][issue, wfc, k]):
            continue
        candidate.append((event["available_session"], event["field"], issue, event))
    assert candidate, (
        "No source-admitted dated WFC numeric release on this eligible calendar"
    )
    _, _, release, event = min(candidate, key=lambda item: (item[0], item[1]))
    cases = {
        "ordinary": ordinary,
        "dated_sec_availability": release,
        "recent_scored_prefix": recent,
    }
    output = RUN / "historical_examples"
    output.mkdir(exist_ok=True)
    manifest = {}
    for name, issue in cases.items():
        date = str(view.sessions[issue])
        all_rows = predictor.snapshot(date)
        single = predictor.one(date, "WFC")
        canonical = next(row for row in all_rows["rows"] if row["symbol"] == "WFC")
        assert canonical == single["row"]
        assert single["future_interval_reference_close_available"] is False
        assert single["inference_reads_future_packets"] is False
        assert all(
            x["dollar_price_forecast"] is None
            for x in single["row"]["forecasts"].values()
        )
        save(output / f"{name}_forecast.json", single)
        label_rows = np.flatnonzero((data["issue"] == issue) & (data["asset"] == wfc))
        assert len(label_rows) == 1
        actual = data["targets"][label_rows[0]]
        later = {
            "separate_later_outcome_attachment": True,
            "never_used_for_issued_snapshot": True,
            "symbol": "WFC",
            "issue": date,
            "realized_returns": {str(h): actual[k] for k, h in enumerate((1, 5, 20))},
            "future_log_daily_rms20": actual[3],
            "future_log_relative_activity20": actual[4],
        }
        save(output / f"{name}_later_outcomes.json", later)
        manifest[name] = {
            "date": date,
            "symbol": "WFC",
            "issuer_split": single["row"]["issuer_split"],
            "forecast": f"{name}_forecast.json",
            "outcomes": f"{name}_later_outcomes.json",
            "forecast_sha256": sha(output / f"{name}_forecast.json"),
            "exact_single_all_row_parity": True,
        }
    save(
        output / "sec_release_evidence.json",
        {
            "record": event,
            "availability_is_filed_plus_session_assumption": True,
            "not_an_independent_identity_validation_record": True,
        },
    )
    save(
        output / "manifest.json",
        {
            "cases": manifest,
            "selection": "first and last eligible WFC development origins, first admitted matching SEC availability; no outcome-selected case",
            "future_inputs_read_by_predictor": 0,
            "bundle": str(bundle),
            "model_parent": predictor.meta["parent"],
            "current_deployment": False,
            "economic_identity_validated": False,
        },
    )
    print(
        {"historical_examples": manifest, "predict_single_all_exact": True}, flush=True
    )


if __name__ == "__main__":
    main()
