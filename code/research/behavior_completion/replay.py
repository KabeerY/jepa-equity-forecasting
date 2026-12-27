"""Historical single/all-company prediction from one frozen admitted snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from scipy.stats import t

from information_expansion.common import RUN as BASE
from information_expansion.model import Encoder, tensor_history
from worldline_models.response_v2.windows import SessionClock

from .common import PROJECT, RUN, read, save, save_torch, setup, sha, utc
from .data import source_view
from .probability import HORIZONS, issue_total_rms
from .train import load_checkpoint


class ServingModel(nn.Module):
    """Only issued-time modules exist in the deployed historical adapter."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder(64)
        self.observable = nn.Linear(64, 8)

    def forward(self, history):
        state = self.encoder(history)
        return {"state": state, "observable": self.observable(state)}


def build_bundle():
    choice = read(RUN / "representation_selection.json")
    parent = choice["parent"]
    path = RUN / "parents" / parent
    value = load_checkpoint(path, "selected.json")
    state = {
        k: v
        for k, v in value["model"].items()
        if k.startswith(("encoder.", "observable."))
    }
    model = ServingModel()
    model.load_state_dict(state, strict=True)
    bundle = RUN / "historical_bundle"
    bundle.mkdir(exist_ok=True)
    save_torch(bundle / "serving.pt", state)
    save(bundle / "normalization.json", read(RUN / "normalization.json"))
    save(bundle / "point_head.json", read(path / "head_repair.json"))
    save(
        bundle / "probabilistic_head.json",
        read(RUN / "probability" / parent / "readout.json"),
    )
    save(
        bundle / "reference_head.json", read(RUN / "probability/ZERO_EWMA/readout.json")
    )
    save(
        bundle / "manifest.json",
        {
            "parent": parent,
            "selected_step": value["cursor"],
            "mode": choice["chosen_cell"][-1],
            "files": {
                p.name: sha(p)
                for p in sorted(bundle.glob("*"))
                if p.is_file() and p.name != "manifest.json"
            },
            "source_data_manifest_sha256": sha(BASE / "final_manifest.json"),
            "fit_contract_sha256": sha(RUN / "fit_contract.json"),
            "future_arrays_teacher_optimizer_or_auxiliary_modules_in_bundle": False,
            "evidence": "private survivor-conditioned modern-vintage historical development; current/live deployment unqualified",
            "at_utc": utc(),
        },
    )
    return bundle


class HistoricalPredictor:
    def __init__(self, bundle=None, cache_dir=None):
        setup()
        self.bundle = bundle or RUN / "historical_bundle"
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else PROJECT / "output/behavior_completion_historical_cache"
        )
        self.meta = read(self.bundle / "manifest.json")
        for name, digest in self.meta["files"].items():
            assert sha(self.bundle / name) == digest, name
        self.view = source_view()
        self.model = ServingModel()
        self.model.load_state_dict(
            torch.load(
                self.bundle / "serving.pt", weights_only=True, map_location="cpu"
            )
        )
        self.model.eval()
        self.norm = read(self.bundle / "normalization.json")
        self.point = read(self.bundle / "point_head.json")
        self.prob = read(self.bundle / "probabilistic_head.json")
        self.reference = read(self.bundle / "reference_head.json")
        self.version = sha(self.bundle / "manifest.json")
        self.clock = SessionClock()

    def snapshot(self, date, use_cache=True):
        if date < "2023-01-01":
            raise ValueError(
                "The packaged selected/calibrated artifact serves post-gap development only; no retrospective issuance before its selection/calibration"
            )
        filename = f"{self.version[:12]}_{date}.json"
        cache = self.cache_dir / filename
        # Archived receipts remain immutable after sealing. New/recomputed dates
        # are runtime outputs, never additions to the research inventory.
        if use_cache:
            for candidate in (RUN / "historical_receipts" / filename, cache):
                if candidate.exists():
                    return read(candidate)
        matches = np.flatnonzero(self.view.sessions == date)
        if not len(matches):
            raise ValueError(
                "No admitted source session for requested date; not a live feed"
            )
        issue = int(matches[0])
        if issue < 126 or self.view.segment[issue - 126] != self.view.segment[issue]:
            raise ValueError("Insufficient or reserved-gap history")
        ends = [self.clock.shift(date, h) for h in HORIZONS]
        if any(date[:4] <= "2021" <= end[:4] for end in ends):
            raise ValueError("Requested future interval crosses reserved2021 ancestry")
        eligible = self.view.eligibility(issue)
        assets = np.flatnonzero(eligible)
        states = []
        pred = []
        with torch.no_grad():
            for subset in np.array_split(
                assets, max(1, int(np.ceil(len(assets) / 128)))
            ):
                if not len(subset):
                    continue
                h = tensor_history(self.view.history(issue, self.meta["mode"], subset))
                result = self.model(h)
                states.append(result["state"].numpy())
                pred.append(result["observable"].numpy())
        state = np.concatenate(states) if states else np.empty((0, 64))
        raw = (
            np.concatenate(pred) * np.asarray(self.norm["target_scale"])
            + self.norm["target_center"]
            if pred
            else np.empty((0, 8))
        )
        x = np.c_[
            np.ones(len(state)),
            ((state - self.point["input_mean"]) / self.point["input_scale"]).clip(
                -10, 10
            ),
        ]
        rms = issue_total_rms(self.view, issue, assets)
        mu = np.zeros((len(assets), 3))
        scales = np.zeros_like(mu)
        df = self.prob["df"]
        for k, h in enumerate(HORIZONS):
            mu[:, k] = (
                x @ np.asarray(self.point["coefficients"][f"return{h}"])
            ) * self.point["target_scale"][k] + self.point["target_mean"][k]
            scale_model = self.prob["scale_models"][str(h)]
            correction = (x @ np.asarray(scale_model["coefficient"])).clip(
                -np.log(10), np.log(10)
            )
            scales[:, k] = (
                rms
                * np.sqrt(h)
                * np.sqrt((df - 2) / df)
                * np.exp(correction)
                * self.prob["calibration"][str(h)]["multiplier"]
            )
        by_asset = {int(a): i for i, a in enumerate(assets)}
        local = datetime.fromisoformat(date + "T18:00:00").replace(
            tzinfo=ZoneInfo("America/New_York")
        )
        rows = []
        for asset, symbol in enumerate(self.view.meta["tickers"]):
            row = {
                "symbol": symbol,
                "cik": str(self.view.ciks[asset]),
                "issuer_split": str(self.view.split[asset]),
                "eligible": bool(eligible[asset]),
            }
            if not eligible[asset]:
                row.update(
                    {
                        "unavailable_reason": "Less than101 valid past returns, missing latest admitted close, or unavailable history",
                        "forecasts": None,
                    }
                )
                rows.append(row)
                continue
            p = by_asset[asset]
            f = {}
            for k, h in enumerate(HORIZONS):
                q = t.ppf(0.9, df) * scales[p, k]
                f[str(h)] = {
                    "future_interval_start_close_session": date,
                    "future_interval_end_close_session": ends[k],
                    "return_location": float(mu[p, k]),
                    "interval80": [float(mu[p, k] - q), float(mu[p, k] + q)],
                    "probability_positive_return": float(
                        t.cdf(mu[p, k] / scales[p, k], df)
                    ),
                    "student_df": df,
                    "student_scale": float(scales[p, k]),
                    "dollar_price_forecast": None,
                }
                reference_model = self.reference["scale_models"][str(h)]
                reference_scale = (
                    rms[p]
                    * np.sqrt(h)
                    * np.sqrt((df - 2) / df)
                    * np.exp(
                        np.clip(
                            reference_model["coefficient"][0], -np.log(10), np.log(10)
                        )
                    )
                    * self.reference["calibration"][str(h)]["multiplier"]
                )
                reference_q = t.ppf(0.9, df) * reference_scale
                f[str(h)]["zero_ewma_reference"] = {
                    "return_location": 0.0,
                    "interval80": [-float(reference_q), float(reference_q)],
                    "probability_positive_return": 0.5,
                }
            history = self.view.history(issue, self.meta["mode"], [asset])
            prior = np.asarray(self.view.arrays["stock"][issue - 1, asset, 4:7])
            volume = np.asarray(
                self.view.arrays["comparable_volume"][issue - 20 : issue, asset]
            )
            known_volume = bool(np.isfinite(volume).sum() >= 16)
            row.update(
                {
                    "forecasts": f,
                    "latest_admitted_close_session": str(self.view.sessions[issue - 1]),
                    "latest_admitted_vendor_comparable_close": float(
                        self.view.arrays["close"][issue - 1, asset]
                    ),
                    "known_close_is_context_not_future_interval_anchor": True,
                    "original_observable_point_outputs": raw[p],
                    "company_state": state[p],
                    "future_daily_rms20_point": float(
                        np.exp(np.clip(raw[p, 3], -20, 5))
                    ),
                    "future_relative_activity20_point": float(
                        np.exp(np.clip(raw[p, 4], -10, 10))
                    )
                    if known_volume
                    else None,
                    "future_exposure20_point": raw[p, 5:]
                    if np.isfinite(prior).all()
                    else None,
                    "history_stock_observed_fraction": history["stock_mask"].mean(
                        (0, 1)
                    ),
                    "facts_observed": history["facts_mask"][0],
                    "facts_publication_age_scaled": history["facts_age"][0],
                    "monitoring_status": "unqualified for economic identity migration",
                }
            )
            rows.append(row)
        receipt = {
            "model_parent": self.meta["parent"],
            "model_bundle_sha256": self.version,
            "data_manifest_sha256": self.meta["source_data_manifest_sha256"],
            "issue_local": local.isoformat(),
            "source_lag_sessions": 1,
            "target_clock": "close i to close i+h, admitted history through i-1",
            "future_interval_reference_close_available": False,
            "inference_reads_future_packets": False,
            "uncertainty_status": "historically fitted/calibrated Student-t marginal approximation; see measured later coverage",
            "economic_identity_validated": False,
            "current_live_deployment": False,
            "canonical_panel_for_single_and_all": True,
            "population": "August current-constituent-conditioned private historical development",
            "rows": rows,
        }
        save(cache, receipt)
        return read(cache)

    def one(self, date, symbol):
        snapshot = self.snapshot(date)
        match = [r for r in snapshot["rows"] if r["symbol"] == symbol.upper()]
        if not match:
            raise ValueError("Symbol is outside the frozen source population")
        return {k: v for k, v in snapshot.items() if k != "rows"} | {"row": match[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--symbol")
    group.add_argument("--all", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    predictor = HistoricalPredictor()
    result = (
        predictor.snapshot(args.date)
        if args.all
        else predictor.one(args.date, args.symbol)
    )
    save(args.out, result)
    print(
        {
            "receipt": args.out,
            "eligible": sum(r["eligible"] for r in result["rows"])
            if args.all
            else result["row"]["eligible"],
            "future_input_reads": 0,
        }
    )
