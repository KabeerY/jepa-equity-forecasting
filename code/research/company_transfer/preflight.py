"""Construct checks, independent accounting checks and disposable local profile."""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch

from .common import BASE, CONFIG, PROJECT, RUN, SOURCE, read, save, sha, utc
from .data import Cache, TransferView
from .learning import batches, setup
from .model import Pretrainer
from .pretrain import step


class CutoffGuard:
    def __init__(self, array, last):
        self.array, self.last = array, last

    def __getitem__(self, key):
        dates = key[0] if isinstance(key, tuple) else key
        if isinstance(dates, slice):
            assert dates.stop is not None and dates.stop <= self.last + 1, "Future array read"
        else:
            assert np.asarray(dates).max() <= self.last, "Future array read"
        return self.array[key]


def check_sources_and_clocks():
    view = TransferView()
    view.normalization = read(RUN / "normalization.json")
    source = read(SOURCE / "manifest.json")
    for name, digest in source["outputs"].items():
        assert sha(SOURCE / name) == digest
    for name, digest in source["references"].items():
        assert sha(PROJECT / name) == digest
    manifest = read(RUN / "data_manifest.json")
    for name, digest in manifest["files"].items():
        assert sha(RUN / name) == digest, name
    assert not any(s.startswith("2021") for s in view.sessions)
    checks, numeric = 0, 0
    for fold in ("pretrain", "fit", "select", "calibrate", "development"):
        data = Cache(fold)
        issue, assets = data.arrays["issue"], data.arrays["asset"]
        end = issue + 121 if fold == "pretrain" else data.arrays["maturity"]
        assert (view.segment[issue - 126] == view.segment[end]).all()
        assert view.canonical[assets].all()
        if fold == "fit":
            assert (data.arrays["role"] == "fit").all()
        if fold == "pretrain":
            assert (view.sessions[end] <= "2014-12-31").all()
            roles = data.arrays["role"]
            assert not set(view.ciks[assets[roles == "fit"]]) & set(view.ciks[assets[roles == "issuer_validation"]])
        else:
            for case in read(data.folder / "case_metadata.json"):
                assert max(case["past_available"]) <= case["cutoff"] < case["target_period"] < case["target_available"]
                checks += 1
        ids = np.unique(np.linspace(0, len(data) - 1, 6).astype(int))
        for row in ids:
            t, asset = int(issue[row]), int(assets[row])
            guarded = copy.copy(view)
            guarded.arrays = {k: CutoffGuard(v, t - 1) for k, v in view.arrays.items()}
            actual = guarded.history(t, "R", [asset])
            cached = data.h([row])
            for key, expected in actual.items():
                observed = cached[key].numpy()
                if key in ("context", "context_mask", "context_age"):
                    observed = observed[0]
                np.testing.assert_array_equal(observed, expected, err_msg=f"{fold}/{row}/{key}")
                numeric += expected.size
            checks += 1
    future = Cache("pretrain").future([0, 1, 2], 120)
    assert not future["stock_mask"][..., 4:8].any()
    assert not future["stock_mask"][:, :19, 1].any()
    assert not future["stock_mask"][:, :19, 8].any()
    assert not future["stock_mask"][:, :59, 3].any()
    assert not future["context_mask"][:, :19, 3:6].any()
    assert not future["facts_mask"].any()
    return {"clock_cases_and_input_rows": checks, "cached_input_values_exactly_reextracted": numeric, "cutoff_guard_blocks_all_issue_day_and_future_reads": True, "future_long_history_indicators_masked": True, "original_and_repaired_hashes_checked": True}


def check_accounting():
    # Independent reconstruction from admitted standard-tag USD rows, rather
    # than calling the cashflow builder that generated the labels.
    frame = pd.read_parquet(BASE / "qualified_facts.parquet")
    for field in ("filed_at", "period_start", "period_end"):
        assert not frame[field].dropna().dt.year.eq(2021).any()
    events = [e for e in read(RUN / "data/business_events.json") if e["fold"] == "fit" and e["role"] == "fit"]
    ids = np.linspace(0, len(events) - 1, 32).astype(int)
    verified = 0
    concepts = ("NetCashProvidedByUsedInOperatingActivities", "PaymentsToAcquirePropertyPlantAndEquipment")
    for index in ids:
        e = events[index]
        group = frame.loc[frame.cik.eq(e["cik"]) & frame.accession.eq(e["target_accession"])]
        end = pd.Timestamp(e["target_period"])
        assets = group.loc[group.concept.eq("Assets") & group.period_end.eq(end), "value"].unique()
        assert len(assets) == 1 and assets[0] > 0
        for j, concept in enumerate(concepts):
            current = group.loc[group.concept.eq(concept) & group.period_end.eq(end) & group.period_start.notna()]
            candidates = []
            for row in current.itertuples():
                days = (row.period_end - row.period_start).days + 1
                if 71 <= days <= 111:
                    candidates.append(row.value / assets[0])
                elif 150 <= days <= 410:
                    old = frame.loc[frame.cik.eq(e["cik"]) & frame.concept.eq(concept) & frame.period_start.eq(row.period_start) & frame.filed_at.le(row.filed_at)]
                    old = old.loc[(end - old.period_end).dt.days.between(71, 111)]
                    if not old.empty:
                        old = old.sort_values(["period_end", "filed_at", "accession"])
                        candidates.append((row.value - old.value.iloc[-1]) / assets[0])
            assert any(np.isclose(v, e["target"][j], atol=1e-10, rtol=1e-8) for v in candidates), (e["target_accession"], concept)
            verified += 1
    return {"independent_quarter_flow_reconstructions": verified, "later_target_values_examined": 0}


def check_resume():
    cfg = read(CONFIG)
    setup(151180)
    data = Cache("pretrain")
    rows = np.flatnonzero(data.arrays["role"] == "fit")[:16]
    original = Pretrainer(cfg)
    optimizer = torch.optim.AdamW(original.parameters(), lr=.0003, weight_decay=.0001)
    step(original, "JEPA", data, rows, 0, cfg, optimizer)
    state = copy.deepcopy(original.state_dict())
    opt = copy.deepcopy(optimizer.state_dict())
    step(original, "JEPA", data, rows, 1, cfg, optimizer)
    resumed = Pretrainer(cfg)
    resumed.load_state_dict(state)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.0003, weight_decay=.0001)
    resumed_optimizer.load_state_dict(opt)
    step(resumed, "JEPA", data, rows, 1, cfg, resumed_optimizer)
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in original.state_dict().items())
    return {"exact_JEPA_optimizer_resume": True, "disposable_optimizer_updates": 3}


def profile():
    cfg = read(CONFIG)
    data = Cache("pretrain")
    rng = np.random.default_rng(151180)
    ids = np.flatnonzero(data.arrays["role"] == "fit")
    rows = rng.choice(ids, cfg["pretraining_batch"], replace=False)
    results = {}
    for arm in ("SUP", "MASK", "JEPA"):
        setup(151180)
        model = Pretrainer(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
        elapsed = []
        for i in range(30):
            start = time.perf_counter()
            step(model, arm, data, rows, i, cfg, optimizer)
            if i >= 10:
                elapsed.append(time.perf_counter() - start)
        results[arm] = {"step_ms_median": 1000 * float(np.median(elapsed)), "step_ms_mean": 1000 * float(np.mean(elapsed)), "disposable_updates": 30, "encoder_parameters": sum(p.numel() for p in model.encoder.parameters()), "total_pretraining_parameters_including_unused_matched_heads": sum(p.numel() for p in model.parameters())}
    per_pass = len(batches(ids, cfg["pretraining_batch"]))
    estimate = sum(v["step_ms_mean"] for v in results.values()) / 1000 * len(cfg["seeds"]) * cfg["pretraining_base_passes"] * per_pass / cfg["workers"]
    return {"arms": results, "per_pass_updates": per_pass, "base_pretraining_optimizer_updates": 3 * len(cfg["seeds"]) * cfg["pretraining_base_passes"] * per_pass, "estimated_base_pretraining_worker_time_s_excluding_probes_IO_and_contention": estimate, "device": "cpu", "worker_threads": 1, "maximum_workers": 2, "disposable_optimizer_updates": 90}


def main():
    assert not (RUN / "preflight.json").exists()
    result = {"sources_and_clocks": check_sources_and_clocks(), "accounting": check_accounting(), "resume": check_resume(), "profile": profile(), "created_at": utc()}
    save(RUN / "preflight.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
