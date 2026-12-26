"""Read-only, receipt-specific inspection of the exact serving information view.

No targets, outcome packets, fitting routines or mutable Forecaster instances are
opened. Snapshot construction is reused from the selected sealed model bundle.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .serving_refresh import RELEASE, RUNTIME, base_input

# Key order is the retained R-view order, not every channel stored in the source.
FEATURES = {
    "stock": [
        ("capital_return_1", "Daily return", "Change in comparable capital value over one trading session.", "percent"),
        ("capital_std_20", "20-day volatility", "Standard deviation of daily returns over the trailing twenty sessions.", "percent"),
        ("quote_high_low_range", "Daily trading range", "The session high divided by its low, minus one.", "percent"),
        ("capital_drawdown_60", "60-day drawdown", "Distance below the trailing sixty-session capital-value peak.", "percent"),
        ("equity_loading_252", "Equity sensitivity", "Trailing 252-session loading on the broad equity driver.", "number"),
        ("duration_loading_252", "Bond sensitivity", "Trailing loading on the long-duration bond driver.", "number"),
        ("credit_loading_252", "Credit sensitivity", "Trailing loading on the high-yield versus investment-grade credit proxy.", "number"),
        ("residual_std_252", "Company residual volatility", "Return variation left after the trailing driver regression.", "percent"),
        ("log_relative_volume_20", "Relative volume (log)", "Log trading volume relative to its twenty-session average.", "number"),
        ("log_dollar_volume", "Dollar volume (log)", "Log of qualified close times trading volume.", "number"),
        ("log_impact_20", "Trading impact (log)", "Transformed trailing return-to-dollar-volume illiquidity measure.", "number"),
        ("opening_gap", "Opening gap", "Opening price change from the prior comparable close.", "percent"),
    ],
    "context": [
        ("equity", "Broad equity return · SPY", "One-session equity-market driver.", "percent"),
        ("duration", "Long-bond return · TLT", "One-session long-duration bond driver.", "percent"),
        ("credit", "Credit proxy · HYG − LQD", "Difference between high-yield and investment-grade ETF returns.", "percent"),
        ("equity_std_20", "Equity volatility · 20 days", "Trailing standard deviation of the equity driver.", "percent"),
        ("duration_std_20", "Bond volatility · 20 days", "Trailing standard deviation of the duration driver.", "percent"),
        ("credit_std_20", "Credit volatility · 20 days", "Trailing standard deviation of the credit proxy.", "percent"),
        ("log_vix", "VIX (log)", "Natural logarithm of the admitted VIX observation.", "number"),
        ("log_vix3m_over_vix", "VIX term structure (log ratio)", "Log of the three-month VIX divided by VIX.", "number"),
    ],
    "facts": [
        ("cash_assets", "Cash / assets", "Dated company-reported cash relative to total assets.", "percent"),
        ("complete_debt_assets", "Debt / assets", "Complete qualified debt total relative to assets.", "percent"),
        ("operating_margin", "Operating margin", "Operating income relative to reported revenue.", "percent"),
        ("revenue_change", "Revenue growth", "Accession-consistent revenue change using available filings.", "percent"),
        ("operating_cash_flow_annual_assets", "Annual operating cash flow / assets", "Annual operating cash flow relative to assets.", "percent"),
        ("operating_cash_flow_quarter_assets", "Quarterly operating cash flow / assets", "Qualified quarter operating cash flow relative to assets.", "percent"),
        ("capex_annual_assets", "Annual capital expenditure / assets", "Annual capital expenditure relative to assets.", "percent"),
        ("capex_quarter_assets", "Quarterly capital expenditure / assets", "Qualified quarter capital expenditure relative to assets.", "percent"),
    ],
    "prior": [
        ("log_total_rms_EWMA20", "Recent total risk (log)", "Log exponentially weighted daily log-return RMS, twenty-session half-life.", "number"),
        ("log_residual_rms252", "Residual risk reference (log)", "Log residual RMS from the trailing 252-session log-return regression.", "number"),
        ("beta_equity_log252", "Equity loading reference", "Trailing log-return sensitivity to the equity driver.", "number"),
        ("beta_duration_log252", "Duration loading reference", "Trailing log-return sensitivity to the duration driver.", "number"),
        ("beta_credit_log252", "Credit loading reference", "Trailing log-return sensitivity to the credit proxy.", "number"),
        ("log_factor_rms_equity20", "Equity risk reference (log)", "Log exponentially weighted equity-driver RMS.", "number"),
        ("log_factor_rms_duration20", "Duration risk reference (log)", "Log exponentially weighted duration-driver RMS.", "number"),
        ("log_factor_rms_credit20", "Credit risk reference (log)", "Log exponentially weighted credit-proxy RMS.", "number"),
        ("log_relative_volume20", "Relative volume reference (log)", "Trailing volume relative to its twenty-session average.", "number"),
        ("log_realized_rms20", "20-day realized risk (log)", "Log RMS of the trailing twenty session log returns.", "number"),
        ("log_realized_rms60", "60-day realized risk (log)", "Log RMS of the trailing sixty session log returns.", "number"),
        ("drawdown60", "Drawdown reference · 60 days", "Past-only capital drawdown used in the financial prior.", "percent"),
        ("loading_fraction252", "Loading observation fraction", "Fraction of the 252-session regression window with qualified observations.", "percent"),
    ],
}
GROUPS = {
    "stock": ("Company prices & trading", "Twelve daily features across 252 trading sessions."),
    "context": ("Market conditions", "Eight daily equity, bond, credit and volatility features."),
    "facts": ("Company financials", "Eight dated SEC ratios, with missingness and publication ages."),
    "prior": ("Historical risk references", "Thirteen past-only values that anchor the forecast."),
}


def _number(value):
    return float(value) if np.isfinite(value) else None


def _snapshot_class(model_folder):
    path = model_folder / "app/worldline_final_build/inputs.py"
    spec = importlib.util.spec_from_file_location("dashboard_sealed_input_snapshot", path)
    if spec is None or spec.loader is None:
        raise ValueError("Saved input reader is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.InputSnapshot


def inspect_saved_inputs(receipt, ticker, *, release=RELEASE, runtime=RUNTIME):
    ticker = ticker.upper()
    record = next((row for row in receipt["forecasts"] if row["ticker"] == ticker), None)
    if record is None:
        raise KeyError("Company is not part of this forecast receipt")
    registry = json.loads((release / "registry.json").read_text())
    alias = receipt["model_alias"]
    folder = (release / registry["models"][registry["aliases"][alias]]).resolve()
    if not folder.is_relative_to(release.resolve()):
        raise ValueError("Saved model path is outside the release")
    if alias == "hybrid":
        folder = folder / "jepa"
    baseline = base_input().resolve() if release == RELEASE else folder / "inputs"
    source = Path(receipt.get("refresh", {}).get("source") or baseline).resolve()
    if source != baseline and not source.is_relative_to(runtime.resolve()):
        raise ValueError("Input source is outside the permitted serving snapshots")
    normal = json.loads((folder / "normalization.json").read_text())
    snapshot = _snapshot_class(folder)(source, normal)
    try:
        return _inspect_snapshot(snapshot, receipt, ticker, record)
    finally:
        # This request owns these mappings, including those in sealed snapshots.
        # The response contains plain JSON values, so no mapped views escape.
        for values in snapshot.arrays.values():
            mapping = getattr(values, "_mmap", None)
            if mapping is not None and not mapping.closed:
                mapping.close()
        # NormalizedArray retains its parent; release that reference cycle too.
        snapshot.cache.clear()


def _inspect_snapshot(snapshot, receipt, ticker, record):
    if snapshot.meta["source_version"] != receipt["source_version"]:
        raise ValueError("Input snapshot version does not match this receipt")
    if snapshot.meta.get("contains_training_targets"):
        raise ValueError("Input inspection refuses snapshots containing training targets")
    names = {str(name): index for index, name in enumerate(snapshot.names)}
    if ticker not in names:
        raise KeyError("Company is not in this input snapshot")
    t, asset = snapshot.issue_index(record["as_of"]), names[ticker]
    if t < 251 or snapshot.segment[t - 251] != snapshot.segment[t]:
        raise ValueError("A complete 252-session input window is unavailable")
    history = snapshot.history([t], [asset], "R", 252)
    eligible, reason = snapshot.eligibility(t, asset)
    groups = []
    for key, descriptors in FEATURES.items():
        raw = np.asarray(snapshot.arrays[key][t] if key == "context" else snapshot.arrays[key][t, asset])
        normalized = snapshot.normalize(raw, key)
        rows = []
        for index, (name, label, description, unit) in enumerate(descriptors):
            present = bool(np.isfinite(raw[index]))
            row = {"key": name, "label": label, "description": description, "unit": unit,
                   "raw_value": _number(raw[index]), "model_value": float(normalized[index]),
                   "available": present}
            if key in ("stock", "context"):
                values = np.asarray(snapshot.arrays[key][t-251:t+1] if key == "context" else snapshot.arrays[key][t-251:t+1, asset])[:, index]
                observed = np.flatnonzero(np.isfinite(values))
                row.update(observed_sessions=int(len(observed)), total_sessions=252,
                           last_observed_session=str(snapshot.sessions[t-251+observed[-1]]) if len(observed) else None)
            elif key == "facts":
                age = int(snapshot.arrays["facts_publication_age"][t, asset, index])
                period_age = int(snapshot.arrays["facts_period_age"][t, asset, index])
                row.update(publication_age_days=age if age < 9999 else None,
                           period_age_days=period_age if period_age < 9999 else None,
                           filing_date=(date.fromisoformat(str(record["as_of"]))-timedelta(days=age)).isoformat() if age < 9999 else None)
            rows.append(row)
        groups.append({"key": key, "title": GROUPS[key][0], "description": GROUPS[key][1], "features": rows})
    # Include the complete normalized information view and masks for export.
    # Extra stored channels are zero/masked exactly as in inference's R view.
    tensors = {
        "history": {key: value[0].tolist() for key, value in history.items()},
        "prior": snapshot.normalize(snapshot.prior[t, asset], "prior").tolist(),
        "prior_mask": np.isfinite(snapshot.prior[t, asset]).tolist(),
        "sigma_daily": _number(np.maximum(snapshot.arrays["sigma_daily"][t, asset], .0001)),
        "beta": np.nan_to_num(snapshot.prior[t, asset, 2:5], nan=0).tolist(),
        "factor_rms": snapshot.arrays["factor_rms"][t].tolist(),
    }
    return {
        "receipt_id": receipt["receipt_id"], "ticker": ticker, "as_of": record["as_of"],
        "issued_at": receipt["issued_at"], "model_id": receipt["model_id"],
        "source_version": receipt["source_version"], "view": "R", "eligible": eligible,
        "reason": reason, "history_sessions": 252, "history_start": str(snapshot.sessions[t-251]),
        "history_end": str(snapshot.sessions[t]), "groups": groups,
        "known_comparable_close": _number(snapshot.arrays["close"][t,asset]),
        "used_feature_counts": {key: len(value) for key, value in FEATURES.items()},
        "excluded_stored_channels": {key: int(snapshot.arrays[key].shape[-1])-len(FEATURES[key]) for key in ("stock", "context", "facts")},
        "normalization": "Fit-only robust centering/scaling, clipped to [-10, 10]. Missing values have zero numeric placeholders and separate false masks.",
        "future_information_included": False, "model_input_tensors": tensors,
        "history_dates": snapshot.sessions[t-251:t+1].tolist(),
        "note": "Latest-row values are shown alongside the full 252-session model information view. Fundamentals keep their original filing ages; predicting does not fetch new filings.",
    }
