"""Bounded source qualification only: no future-period model scoring or fitting.

The 2021 reserve is filtered in Arrow before numerical conversion. Constant
overlap units and source coverage are evidence, not full source admission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def cache_audit(project, output):
    sys.path.insert(0, str(project / "code/modeling"))
    from worldline_models.response_v2.windows import SessionClock

    clock = SessionClock()
    roster = read(
        project
        / "artifacts/research/response_v2/issuer_2026-11-12/frozen_formation_roster.json"
    )
    claims = {r["security_id"]: r for r in roster["claims"]}
    selected = [claims[s] for s in roster["selected_security_ids"]]
    aliases = {
        r["formation_ticker"]: "GL"
        if r["formation_ticker"] == "TMK"
        else r["formation_ticker"]
        for r in selected
    }
    windows = {
        "overlap": ["2017-01-03", "2018-03-27"],
        "continuation": ["2018-03-28", "2020-12-31"],
        "later_stress": ["2022-01-03", "2026-08-28"],
    }
    dates = {k: set(clock.span(*v)) for k, v in windows.items()}
    cache_path = project / "data/processed/prices/sp500_stocks.parquet"
    cache = pd.read_parquet(
        cache_path,
        filters=[
            [
                ("date", ">=", pd.Timestamp(a)),
                ("date", "<=", pd.Timestamp(b)),
                ("ticker", "in", list(aliases.values())),
            ]
            for a, b in windows.values()
        ],
    )
    assert not cache.date.dt.year.eq(2021).any()
    cache["session"] = cache.date.dt.strftime("%Y-%m-%d")
    wiki_path = (
        project
        / "data/raw/response_v2/wiki_archive/candidate_histories_2010_2018_audit_only.parquet"
    )
    wiki = pd.read_parquet(
        wiki_path,
        filters=[
            ("date", ">=", windows["overlap"][0]),
            ("date", "<=", windows["overlap"][1]),
        ],
    )
    records = []
    exited = {
        "DTV": "2015-07-24",
        "PCP": "2016-01-29",
        "MEG": "2014-12-19",
        "LMCA": "2016-04-18",
    }
    for claim in selected:
        symbol = claim["formation_ticker"]
        rows = (
            cache.loc[cache.ticker.eq(aliases[symbol])]
            .set_index("session")
            .sort_index()
        )
        if rows.index.duplicated().any():
            raise ValueError("Duplicate cache dates: " + symbol)
        record = {
            "security_id": claim["security_id"],
            "issuer_id": claim["issuer_id"],
            "formation_ticker": symbol,
            "lookup_ticker": aliases[symbol],
            "identity_status": "lookup_only_original_security_continuity_not_fully_qualified",
            "cached_rows": len(rows),
            "coverage": {},
        }
        for name, grid in dates.items():
            subset = rows.loc[rows.index.isin(grid)]
            positive = (
                np.isfinite(subset.close.to_numpy(float))
                & subset.close.gt(0).to_numpy()
            )
            record["coverage"][name] = {
                "candidate_sessions": len(grid),
                "positive_close_sessions": int(positive.sum()),
                "fraction": float(positive.sum() / len(grid)),
            }
        if symbol in exited:
            record["later_quote_requirement"] = (
                "original_security_ended_before_continuation; qualify terminal treatment rather than seek later original-symbol quotes"
            )
            record["audited_original_exit"] = exited[symbol]
        else:
            record["later_quote_requirement"] = (
                "original_security_quote_and_action_continuity_needed_until_verified_exit"
            )
        if len(rows):
            original_symbol = "GHC" if symbol == "WPO" else symbol
            old = wiki.loc[wiki.ticker.eq(original_symbol)].set_index("date")
            overlap = (
                old[["close", "split_ratio"]]
                .join(rows[["close"]], how="inner", lsuffix="_wiki", rsuffix="_cache")
                .dropna()
            )
            if len(overlap):
                ratio = overlap.close_wiki.to_numpy(
                    float
                ) / overlap.close_cache.to_numpy(float)
                multiplier = float(np.median(ratio))
                relative = np.abs(ratio / multiplier - 1)
                record["close_basis_overlap"] = {
                    "sessions": len(overlap),
                    "median_wiki_over_cache_multiplier": multiplier,
                    "max_relative_multiplier_deviation": float(relative.max()),
                    "p99_relative_deviation": float(np.quantile(relative, 0.99)),
                    "within_0_1_percent_constant_multiplier": bool(
                        (relative <= 0.001).all()
                    ),
                    "material_unit_difference_from_raw_wiki": bool(
                        abs(multiplier - 1) > 0.001
                    ),
                    "caveat": "A constant multiplicative overlap is not proof of later identity/actions, full raw units, use rights or publication times",
                }
            record["retrieved_at"] = sorted(rows.retrieved_at.unique().tolist())
        records.append(record)
    proxy_path = project / "data/processed/prices/market_context.parquet"
    proxies = pd.read_parquet(
        proxy_path,
        filters=[
            [
                ("date", ">=", pd.Timestamp(a)),
                ("date", "<=", pd.Timestamp(b)),
                ("ticker", "in", ["SPY", "TLT", "HYG", "LQD"]),
            ]
            for a, b in windows.values()
        ],
    )
    assert not proxies.date.dt.year.eq(2021).any()
    proxies["session"] = proxies.date.dt.strftime("%Y-%m-%d")
    proxy_report = []
    for ticker, group in proxies.groupby("ticker"):
        proxy_report.append(
            {
                "ticker": ticker,
                "coverage": {
                    name: {
                        "positive_close_sessions": int(
                            group.loc[group.session.isin(grid)].close.gt(0).sum()
                        ),
                        "candidate_sessions": len(grid),
                    }
                    for name, grid in dates.items()
                },
            }
        )
    report = {
        "status": "later_source_coverage_and_units_audited_not_admitted",
        "roster_hash": roster["roster_hash"],
        "window_contract": windows,
        "cache_sha256": sha(cache_path),
        "wiki_extract_sha256": sha(wiki_path),
        "proxy_cache_sha256": sha(proxy_path),
        "selected_securities": records,
        "proxies": proxy_report,
        "numeric_2021_loaded": False,
        "later_model_scores_computed": False,
        "optimizer_updates": 0,
        "full_gate_passed": False,
        "constant_multiplier_audit_tolerance": 0.001,
        "interpretation": "Overlap diagnostic only. Original full-manifest identity, basis, actions, rights and clock gates are unchanged.",
    }
    save(output / "local_cache_audit.json", report)
    return report


def public_probes(project, output):
    sys.path.insert(0, str(project / "code/research"))
    from probe_response_v2_free_sources import retrieve

    specs = [
        ("NOV", "106.NOV"),
        ("LEE", "106.LEE"),
        ("GHC", "106.GHC"),
        ("DISH", "105.DISH"),
        ("USG", "106.USG"),
        ("WBC", "106.WBC"),
    ]
    raw_dir = project / "data/raw/response_v2/later_sources_2026-11-12"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def probe(item):
        symbol, code = item
        params = dict(
            secid=code,
            klt="101",
            fqt="0",
            beg="20180328",
            end="20201231",
            lmt=5000,
            fields1="f1,f2,f3,f4,f5,f6",
            fields2="f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        )
        url = (
            "https://push2his.eastmoney.com/api/qt/stock/kline/get?"
            + urllib.parse.urlencode(params)
        )
        path = raw_dir / f"eastmoney_{symbol}_20180328_20201231.json"
        result = {
            "symbol_hint": symbol,
            "requested": ["2018-03-28", "2020-12-31"],
            "source_qualified": False,
        }
        try:
            raw, metadata = retrieve(url, path)
            data = json.loads(raw).get("data") or {}
            rows = data.get("klines") or []
            if any(not "2018-03-28" <= r[:10] <= "2020-12-31" for r in rows):
                raise ValueError("Response exceeded requested non-reserved window")
            result.update(
                rows=len(rows),
                returned_code=data.get("code"),
                returned_name=data.get("name"),
                first=rows[:1],
                last=rows[-1:],
                retrieval=metadata,
            )
        except Exception as error:
            result["error"] = str(error)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(probe, specs))
    result = {
        "status": "bounded_free_candidate_requests_complete",
        "probes": rows,
        "max_concurrent_requests": 2,
        "contacted_anyone": False,
        "paid_sources": False,
        "accounts_created": False,
        "source_qualified": False,
        "full_gate_passed": False,
        "numeric_2021_requested": False,
        "pending": "Original issuer/class binding, independent raw-price overlap, actions, source-use rights and arrival clock remain separate qualification tasks",
    }
    save(output / "public_probes.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-probes", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = cache_audit(args.project.resolve(), args.output)
    print(
        json.dumps(
            {
                "stage": "local_cache",
                "matched": sum(
                    r["cached_rows"] > 0 for r in report["selected_securities"]
                ),
                "selected": len(report["selected_securities"]),
            }
        ),
        flush=True,
    )
    if args.public_probes:
        probes = public_probes(args.project.resolve(), args.output)
        print(
            json.dumps(
                {
                    "stage": "public_probes",
                    "results": [
                        {k: r.get(k) for k in ["symbol_hint", "rows", "error"]}
                        for r in probes["probes"]
                    ],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
