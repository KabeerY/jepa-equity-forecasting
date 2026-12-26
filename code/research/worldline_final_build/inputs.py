"""Input-only snapshots. This module never opens a target or future-packet file."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class NormalizedArray:
    def __init__(self, source, name):
        self.source, self.name = source, name

    def __getitem__(self, index):
        return self.source.normalize(self.source.arrays[self.name][index], self.name)


class InputSnapshot:
    def __init__(self, folder, normalization):
        self.folder = Path(folder).resolve()
        self.meta = json.loads((self.folder / "source.json").read_text())
        self.sessions = np.asarray(self.meta["sessions"])
        self.days = self.sessions.astype("datetime64[D]")
        self.segment = np.asarray(self.meta["segment"], np.int16)
        self.parts = [np.flatnonzero(self.segment == i) for i in np.unique(self.segment)]
        self.ciks = np.asarray(self.meta["ciks"])
        self.roles = np.asarray(self.meta["issuer_split"])
        self.names = np.asarray(self.meta["tickers"])
        _, first = np.unique(self.ciks, return_index=True)
        self.canonical = np.zeros(len(self.ciks), bool)
        self.canonical[first] = True
        self.arrays = {}
        for name, relative in self.meta["arrays"].items():
            path = (self.folder / relative).resolve()
            if not path.is_relative_to(self.folder):
                raise ValueError("Snapshot paths must remain inside the bundle")
            self.arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        self.prior = self.arrays["prior"]
        self.normal = normalization
        self.cache = {name: NormalizedArray(self, name) for name in ("stock", "context", "facts", "prior")}
        self.calendar = np.asarray(self.meta["exchange_calendar"])
        if any(str(x).startswith("2021") for x in self.sessions):
            raise ValueError("Reserved-year numerical observations are excluded")

    def normalize(self, values, key):
        normal = self.normal[key]
        return np.where(
            np.isfinite(values),
            ((values - np.asarray(normal["center"], np.float32))
             / np.asarray(normal["scale"], np.float32)).clip(-10, 10),
            0,
        ).astype(np.float32)

    def history(self, issues, assets, view="X", length=252):
            issues, assets = np.asarray(issues, int), np.asarray(assets, int)
            if (
                (issues < length - 1)
                | (self.segment[np.maximum(issues - length + 1, 0)] != self.segment[issues])
            ).any():
                raise ValueError("History crosses missing/reserved ancestry")
            times = issues[:, None] + np.arange(-length + 1, 1)
            stock = np.asarray(self.arrays["stock"][times, assets[:, None]])
            context = np.asarray(self.arrays["context"][times])
            sm, cm = np.isfinite(stock), np.isfinite(context)
            sn = np.asarray(self.cache["stock"][times, assets[:, None]]).copy()
            cn = np.asarray(self.cache["context"][times]).copy()
            facts = np.asarray(self.cache["facts"][issues, assets]).copy()
            fm = np.isfinite(self.arrays["facts"][issues, assets])
            age = np.asarray(self.arrays["facts_publication_age"][issues, assets])
            period = np.asarray(self.arrays["facts_period_age"][issues, assets])
            known = age < 9999
            memory = np.asarray(self.arrays["filing_memory"][issues, assets], int)
            valid_memory = memory >= 0
            safe = np.maximum(memory, 0)
            fv = np.asarray(self.cache["facts"][safe, assets[:, None]]).copy()
            fmask = (
                np.isfinite(self.arrays["facts"][safe, assets[:, None]])
                & valid_memory[..., None]
            )
            pa = np.asarray(
                self.arrays["facts_publication_age"][safe, assets[:, None]], float
            )
            fa = np.asarray(self.arrays["facts_period_age"][safe, assets[:, None]], float)
            elapsed = (self.days[issues, None] - self.days[safe]).astype(int)
            fknown = (pa < 9999) & valid_memory[..., None]
            pa = np.where(fknown, pa + elapsed[..., None], 0)
            fa = np.where(fknown, fa + elapsed[..., None], 0)
            fv[~fmask] = 0
            if view == "R":
                sn[..., 12:] = 0
                sm[..., 12:] = False
                cn[..., 8:] = 0
                cm[..., 8:] = False
                facts[..., 8:] = 0
                fm[..., 8:] = False
                known[..., 8:] = False
                valid_memory[:] = False
                fv[:] = 0
                fmask[:] = False
                fknown[:] = False
                pa[:] = 0
                fa[:] = 0
            elif view != "X":
                raise ValueError(view)
            last = np.where(sm, np.arange(length)[None, :, None], -1).max(1)
            clast = np.where(cm, np.arange(length)[None, :, None], -1).max(1)
            sa = np.where(last >= 0, length - 1 - last, length).astype(np.float32) / length
            ca = (
                np.where(clast >= 0, length - 1 - clast, length).astype(np.float32) / length
            )
            if view == "R":
                sa[..., 12:] = 0
                ca[..., 8:] = 0
            return {
                "stock": sn,
                "stock_mask": sm,
                "context": cn,
                "context_mask": cm,
                "facts": facts,
                "facts_mask": fm,
                "facts_known": known,
                "facts_age": np.where(known, np.log1p(age) / np.log(461), 0).astype(
                    np.float32
                ),
                "facts_period_age": np.where(
                    known, np.log1p(period) / np.log(461), 0
                ).astype(np.float32),
                "stock_age": sa,
                "context_age": ca,
                "counts": np.asarray(
                    self.arrays["loading_counts"][issues, assets], np.float32
                )
                / 252,
                "filing_values": fv,
                "filing_mask": fmask,
                "filing_known": fknown,
                "filing_age": (np.log1p(pa) / np.log(461)).astype(np.float32),
                "filing_period_age": (np.log1p(fa) / np.log(461)).astype(np.float32),
                "filing_available": valid_memory,
            }

    def issue_index(self, as_of):
        positions = np.flatnonzero(self.sessions == str(as_of)[:10])
        if len(positions) != 1:
            raise ValueError("no_admitted_exchange_session")
        return int(positions[0])

    def horizon_end(self, as_of, horizon):
        position = int(np.searchsorted(self.calendar, as_of))
        if position >= len(self.calendar) or self.calendar[position] != as_of:
            raise ValueError("issue_not_in_exchange_calendar")
        if position + horizon >= len(self.calendar):
            raise ValueError("horizon_beyond_calendar_snapshot")
        return str(self.calendar[position + horizon])

    def eligibility(self, t, asset, length=252):
        if t < length - 1 or self.segment[t - length + 1] != self.segment[t]:
            return False, "history_crosses_gap_or_is_too_short"
        close = self.arrays["close"][t, asset]
        if not np.isfinite(close) or close <= 0:
            return False, "missing_known_comparable_close"
        observed = np.isfinite(self.arrays["stock"][t - length + 1:t + 1, asset, 0])
        if observed.sum() < np.ceil(.9 * length):
            return False, "insufficient_observed_return_history"
        if not np.isfinite(self.prior[t, asset, 0]):
            return False, "missing_issue_risk_reference"
        return True, None

    def raw_summary(self, issues, assets, history):
        prior = self.normalize(self.prior[issues, assets], "prior")
        pieces = [prior, np.isfinite(self.prior[issues, assets]),
                  history["stock"][:, -1], history["stock_mask"][:, -1],
                  history["context"][:, -1], history["context_mask"][:, -1]]
        for key in ("facts", "facts_mask", "facts_known", "facts_age", "facts_period_age",
                    "stock_age", "context_age", "counts", "filing_values", "filing_mask",
                    "filing_known", "filing_age", "filing_period_age", "filing_available"):
            pieces.append(history[key].reshape(len(issues), -1))
        for width in (5, 20, 60, 126, 252):
            values = history["stock"][:, -width:, [0, 8]]
            valid = history["stock_mask"][:, -width:, [0, 8]]
            count = valid.sum(1)
            pieces.extend(((values * valid).sum(1) / np.maximum(count, 1),
                           np.sqrt((values**2 * valid).sum(1) / np.maximum(count, 1)),
                           count / width))
        result = np.concatenate(pieces, axis=1).astype(np.float32)
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite issue-only summary")
        return result
