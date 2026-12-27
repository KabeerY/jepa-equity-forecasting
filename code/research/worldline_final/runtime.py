"""Issue-only historical inference. Does not open a training/outcome dataset."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from worldline_models.response_v2.windows import SessionClock

from .common import RUN, SOURCE, setup, sha
from .data import Source
from .distributions import numpy_scores
from .model import ForecastModel


class Forecaster:
    def __init__(self, checkpoint, device="cpu", source=None):
        setup(161160)
        self.path = Path(checkpoint)
        payload = torch.load(self.path, map_location="cpu", weights_only=False)
        assert "state_dict" in payload and "optimizer" not in payload
        self.spec, self.view = payload["spec"], payload["source_view"]
        self.device = device
        self.model = ForecastModel(self.spec).to(device).eval()
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.source = source or Source()
        self.clock = SessionClock()
        self.normal_prior = np.load(RUN / "normalized/prior.npy", mmap_mode="r")
        self.prior = np.load(RUN / "physical/prior.npy", mmap_mode="r")
        self.names = np.asarray(self.source.meta["tickers"])
        self.checkpoint_sha256 = sha(self.path)

    def issue_index(self, as_of):
        found = np.flatnonzero(self.source.sessions == str(as_of)[:10])
        if len(found) != 1:
            raise ValueError(
                "No admitted exchange session on this date; use an explicit supported date"
            )
        return int(found[0])

    def eligibility(self, t, asset):
        length = self.spec["history"]
        if (
            t < length - 1
            or self.source.segment[t - length + 1] != self.source.segment[t]
        ):
            return False, "history_crosses_gap_or_is_too_short"
        close = self.source.arrays["close"][t, asset]
        if not np.isfinite(close) or close <= 0:
            return False, "missing_known_comparable_close"
        valid = np.isfinite(
            self.source.arrays["stock"][t - length + 1 : t + 1, asset, 0]
        )
        if valid.sum() < np.ceil(0.9 * length):
            return False, "insufficient_observed_return_history"
        if not np.isfinite(self.prior[t, asset, 0]):
            return False, "missing_issue_risk_reference"
        return True, None

    def inputs(self, t, assets):
        assets = np.asarray(assets, int)
        issues = np.full(len(assets), t, int)
        history = {
            k: torch.as_tensor(v, device=self.device)
            for k, v in self.source.history(
                issues, assets, self.view, self.spec["history"]
            ).items()
        }
        prior = np.asarray(self.prior[t, assets])

        def tensor(value):
            return torch.tensor(
                np.asarray(value), device=self.device, dtype=torch.float32
            )

        return {
            "history": history,
            "prior": tensor(self.normal_prior[t, assets]),
            "prior_mask": torch.tensor(np.isfinite(prior), device=self.device),
            "sigma_daily": tensor(np.maximum(np.exp(prior[:, 0]), 0.0001)),
            "beta": tensor(np.nan_to_num(prior[:, 2:5], nan=0)),
            "factor_rms": tensor(np.exp(prior[:, 5:8])),
        }

    @torch.no_grad()
    def raw(self, t, assets, scenario=None):
        batch = self.inputs(t, assets)
        condition = None
        if scenario is not None:
            # Explicit user-supplied standardized query, never fetched future data.
            condition = torch.as_tensor(
                scenario, device=self.device, dtype=torch.float32
            )
            if condition.shape == (3, 6):
                condition = condition[None].expand(len(assets), -1, -1)
            if (
                condition.shape != (len(assets), 3, 6)
                or not torch.isfinite(condition).all()
            ):
                raise ValueError(
                    "Scenario must supply finite [horizon,6] standardized conditional queries"
                )
        out = self.model(batch, condition)
        return {
            key: value.detach().cpu().numpy()
            for key, value in out.items()
            if isinstance(value, torch.Tensor)
        }

    def _records(self, t, assets, scenario=None, batch_size=256):
        records = []
        scenario = None if scenario is None else np.asarray(scenario)
        if scenario is not None and scenario.ndim == 3 and len(scenario) != len(assets):
            raise ValueError(
                "Per-company scenarios must match the eligible company list"
            )
        for start in range(0, len(assets), batch_size):
            part = assets[start : start + batch_size]
            part_scenario = (
                scenario[start : start + len(part)]
                if scenario is not None and scenario.ndim == 3
                else scenario
            )
            out = self.raw(t, part, part_scenario)
            scores = numpy_scores(
                np.zeros((len(part), 3)),
                (out["weights"], out["location"], out["scale"]),
            )
            # The scoring helper also calculates scores at its supplied y.
            # Inference has no observed y and never exposes those two values.
            scores.pop("crps")
            scores.pop("nll")
            for j, asset in enumerate(part):
                receipt = {
                    "symbol": str(self.names[asset]),
                    "CIK": str(self.source.ciks[asset]),
                    "issuer_role": str(self.source.roles[asset]),
                    "as_of_session": str(self.source.sessions[t]),
                    "issue_at": datetime.fromisoformat(
                        str(self.source.sessions[t]) + "T18:00:00"
                    )
                    .replace(tzinfo=ZoneInfo("America/New_York"))
                    .isoformat(),
                    "status": "supported_historical_forecast",
                    "source_end": str(self.source.sessions[-1]),
                    "source_manifest_sha256": sha(SOURCE / "manifest.json"),
                    "checkpoint_sha256": self.checkpoint_sha256,
                    "view": self.view,
                    "unit": "log comparable-capital close ratio; ordinary dividends excluded",
                    "dollar_price_mapping": "not independently verified; no USD forecast emitted",
                    "current_deployment_qualified": False,
                    "forecasts": {},
                }
                for h_index, h in enumerate((1, 5, 20)):
                    endpoint = self.clock.shift(str(self.source.sessions[t]), h)
                    if endpoint[:4] == "2021":
                        receipt["forecasts"][str(h)] = {
                            "status": "unsupported_reserved_year",
                            "horizon_end_session": endpoint,
                        }
                        continue
                    receipt["forecasts"][str(h)] = {
                        key: float(value[j, h_index]) for key, value in scores.items()
                    }
                    receipt["forecasts"][str(h)]["horizon_end_session"] = endpoint
                    if scenario is not None:
                        receipt["forecasts"][str(h)][
                            "assumed_scenario_conditional_log_return"
                        ] = float(out["conditional_location"][j, h_index])
                records.append(receipt)
        return records

    def predict(self, company, as_of, scenario=None):
        matches = np.flatnonzero(self.names == company.upper())
        if len(matches) != 1:
            return {
                "symbol": company,
                "status": "unsupported",
                "reason": "symbol_not_in_admitted_snapshot",
            }
        try:
            t = self.issue_index(as_of)
        except ValueError:
            return {
                "symbol": company,
                "as_of_session": as_of,
                "status": "unsupported",
                "reason": "no_admitted_exchange_session",
            }
        asset = int(matches[0])
        eligible, reason = self.eligibility(t, asset)
        if not eligible:
            return {
                "symbol": company,
                "as_of_session": as_of,
                "status": "unsupported",
                "reason": reason,
            }
        return self._records(t, [asset], scenario)[0]

    def predict_all(self, as_of, scenario=None, batch_size=256):
        try:
            t = self.issue_index(as_of)
        except ValueError:
            return {
                "as_of_session": as_of,
                "status": "unsupported",
                "reason": "no_admitted_exchange_session",
                "supported": [],
                "unsupported": [],
                "universe_securities": len(self.names),
            }
        assets, unsupported = [], []
        for asset, name in enumerate(self.names):
            eligible, reason = self.eligibility(t, asset)
            if eligible:
                assets.append(asset)
            else:
                unsupported.append(
                    {"symbol": str(name), "status": "unsupported", "reason": reason}
                )
        return {
            "as_of_session": as_of,
            "supported": self._records(t, assets, scenario, batch_size),
            "unsupported": unsupported,
            "universe_securities": len(self.names),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--as-of", required=True)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--company")
    query.add_argument("--all", action="store_true")
    args = parser.parse_args()
    forecaster = Forecaster(args.checkpoint)
    result = (
        forecaster.predict_all(args.as_of)
        if args.all
        else forecaster.predict(args.company, args.as_of)
    )
    import json

    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
