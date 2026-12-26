"""Recompute historical-cohort qualification; authorization flags confer no eligibility.

The manifest carries reviewed source interpretations AND their locally pinned primary
evidence. Numerical coverage, identities, overlaps, action paths and clocks are checked
from the actual artifacts. This validates a disclosed retrospective vintage, not a
claim that final corrected historical bars were observed live in 2013.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .features import compile_features, panel_from_frame
from .formation import freeze_formation
from .schema import digest, timestamp
from .windows import CapitalStep, ClaimMark, DistributedClaim, SessionClock, capital_path


class DataGateError(ValueError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__("Historical data gate failed: " + "; ".join(report["failures"][:8]))


def pinned_file(project: Path, record: dict) -> Path:
    path = (project / record["file"]).resolve()
    if not path.is_relative_to(project.resolve()):
        raise ValueError("Manifest evidence path is outside this project")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Missing or changed pinned evidence: " + str(record["file"]))
    return path


def _evidence(project: Path, record: dict) -> None:
    path = pinned_file(project, record)
    excerpt = " ".join(record.get("excerpt", "").split()).lower()
    content = " ".join(path.read_text(errors="replace").split()).lower()
    if len(excerpt) < 20 or excerpt not in content:
        raise ValueError("Reviewed assertion needs a matching source excerpt: " + str(path))


def _step(value: dict) -> CapitalStep:
    fields = dict(value)
    fields["distributions"] = tuple(DistributedClaim(**v) for v in fields.get("distributions", []))
    fields["claim_marks"] = tuple(ClaimMark(**v) for v in fields.get("claim_marks", []))
    return CapitalStep(**fields)


def validate_financial_manifest(project: Path, path: Path) -> tuple:
    """Return qualified canonical panel/features only after every original gate passes."""
    project, path = project.resolve(), path.resolve()
    manifest = json.loads(path.read_text())
    report = {
        "schema_version": "response_v2_data_gate_v1",
        "manifest": str(path),
        "failures": [],
        "coverage": [],
        "financial_optimization_enabled": False,
        "reserved_2021_arrays_read": False,
    }
    required = {
        "schema_version",
        "evidence",
        "formation_roster",
        "prices",
        "sources",
        "identity_intervals",
        "actions",
        "action_inventory",
        "overlap_prices",
        "start",
        "end",
        "manifest_hash",
    }
    missing = sorted(required - set(manifest))
    if missing:
        report["failures"].append("Missing verified-manifest fields: " + ", ".join(missing))
        raise DataGateError(report)
    if (
        manifest["schema_version"] != "response_v2_financial_manifest_v1"
        or manifest["evidence"] != "retrospective"
    ):
        report["failures"].append("Wrong financial manifest schema/evidence kind")
    if (
        digest({k: v for k, v in manifest.items() if k != "manifest_hash"})
        != manifest["manifest_hash"]
    ):
        report["failures"].append("Manifest content hash differs")
    if manifest["start"] > "2013-11-15" or manifest["end"] < "2022-12-30":
        report["failures"].append(
            "Original formation, 2019/2020 development and supported 2022 stress period required"
        )
    try:
        roster_path = pinned_file(project, manifest["formation_roster"])
        roster = freeze_formation(project, roster_path)
    except (ValueError, KeyError, OSError) as error:
        report["failures"].append("Formation proof: " + str(error))
        raise DataGateError(report) from error
    asset_ids = tuple(roster["selected_security_ids"])
    factor_ids = ("ETF:SPY", "ETF:TLT", "ETF:HYG", "ETF:LQD")
    all_ids = (*asset_ids, *factor_ids)
    source_ids = set()
    source_map = {}
    for source in manifest["sources"]:
        try:
            sid = source["source_id"]
            if sid in source_ids:
                raise ValueError("Duplicate source ID")
            source_ids.add(sid)
            source_map[sid] = source
            for name in ("rights_evidence", "raw_basis_evidence", "clock_evidence"):
                _evidence(project, source[name])
            if (
                source["permitted_use"] != "local_research"
                or source["price_basis"] != "as_traded_unadjusted"
            ):
                raise ValueError("Research use or raw-price basis not supported")
            if source["clock_policy"]["kind"] not in (
                "documented_publication_timestamp",
                "conservative_close_plus_minutes",
            ):
                raise ValueError("Unknown historical availability policy")
            if (
                source["clock_policy"]["kind"] == "conservative_close_plus_minutes"
                and source["clock_policy"].get("minutes", 0) < 60
            ):
                raise ValueError(
                    "Source-specific conservative lag needs at least 60 minutes "
                    "and cited delay evidence"
                )
            if not source.get("vintage_limitations") or not source.get("review_rationale"):
                raise ValueError("Missing retrospective vintage/rights/clock review")
            for record in source["raw_files"]:
                pinned_file(project, record)
        except (ValueError, KeyError, OSError) as error:
            report["failures"].append("Source proof: " + str(error))
    try:
        identities = json.loads(pinned_file(project, manifest["identity_intervals"]).read_text())
        action_data = json.loads(pinned_file(project, manifest["actions"]).read_text())
        inventory = json.loads(pinned_file(project, manifest["action_inventory"]).read_text())
        price_path = pinned_file(project, manifest["prices"])
    except (ValueError, KeyError, OSError) as error:
        report["failures"].append("Pinned price/identity/action artifact: " + str(error))
        raise DataGateError(report) from error
    # Pushdown precedes numeric decode. No reserve values reach a DataFrame/array.
    frame = pd.read_parquet(
        price_path, filters=[[("session", "<", "2021-01-01")], [("session", ">=", "2022-01-01")]]
    )
    columns = {
        "source_id",
        "price_basis",
        "vintage",
        "session",
        "security_id",
        "issuer_id",
        "currency",
        "venue",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "split_ratio",
        "available_at",
    }
    if columns - set(frame):
        report["failures"].append(
            "Canonical price provenance/fields missing: " + str(sorted(columns - set(frame)))
        )
        raise DataGateError(report)
    if set(frame.security_id) != set(all_ids):
        report["failures"].append(
            "Canonical price IDs differ from the frozen 32 securities and four factor ETFs"
        )
    if (frame.price_basis != "as_traded_unadjusted").any() or (frame.currency != "USD").any():
        report["failures"].append("Adjusted or non-USD values in the capital-return domain")
    if frame.duplicated(["session", "security_id"]).any():
        report["failures"].append("Multiple source vintages selected for one canonical bar")
        raise DataGateError(report)
    clock = SessionClock()
    numeric = frame[["open", "high", "low", "close", "volume", "split_ratio"]].to_numpy(float)
    valid = (
        np.isfinite(numeric).all(1)
        & (numeric[:, :4] > 0).all(1)
        & (numeric[:, 4] >= 0)
        & (numeric[:, 5] > 0)
    )
    valid &= (numeric[:, 1] >= numeric[:, :4].max(1)) & (numeric[:, 2] <= numeric[:, :4].min(1))
    if not valid.all():
        report["failures"].append(
            f"{int((~valid).sum())} invalid OHLCV/split bars must be "
            "unresolved records, not active quotes"
        )
    if set(frame.source_id) - source_ids:
        report["failures"].append("Unreviewed price source ID")
    for source_id, group in frame.groupby("source_id"):
        source = source_map.get(source_id)
        if source is None:
            continue
        try:
            times = pd.to_datetime(group.available_at, utc=True)
            close = pd.to_datetime(group.session.map(clock.close), utc=True)
            policy = source["clock_policy"]
            if policy["kind"] == "conservative_close_plus_minutes":
                minimum = close + pd.Timedelta(minutes=policy["minutes"])
                if (times < minimum).any():
                    report["failures"].append(
                        "Bar precedes reviewed conservative source lag: " + source_id
                    )
            elif (
                "published_at" not in group
                or (times < pd.to_datetime(group.published_at, utc=True)).any()
            ):
                report["failures"].append(
                    "Bar publication timestamp absent or after claimed availability: " + source_id
                )
        except (ValueError, KeyError) as error:
            report["failures"].append("Source clock: " + str(error))
    claims = {row["security_id"]: row for row in roster["claims"]}
    from .source_quotes import verify_raw_quotes

    try:
        report["raw_quote_reconciliation"] = verify_raw_quotes(
            project, frame, manifest["sources"], identities
        )
    except (ValueError, KeyError, OSError) as error:
        report["failures"].append("Raw source reconciliation: " + str(error))
    expected_issuers = {name: claims[name]["issuer_id"] for name in asset_ids}
    expected_issuers.update({name: "FUND:" + name.split(":")[1] for name in factor_ids})
    by_id = {name: [] for name in all_ids}
    for interval in identities:
        name = interval.get("security_id")
        if name not in by_id:
            report["failures"].append("Unselected/unknown identity interval: " + str(name))
            continue
        by_id[name].append(interval)
        try:
            if (
                interval["issuer_id"] != expected_issuers[name]
                or interval["currency"] != "USD"
                or interval["venue"] not in ("XNYS", "XNAS")
            ):
                raise ValueError("Issuer, currency or venue mismatch")
            _evidence(project, interval["evidence"])
            if timestamp(interval["evidence_available_at"]) > timestamp(
                clock.issue(interval["effective_from"])
            ):
                raise ValueError("Identity proof became public after its interval starts")
            source_rows = frame.loc[
                (frame.security_id == name)
                & (frame.session >= interval["effective_from"])
                & (frame.session <= interval["effective_through"])
            ]
            if (source_rows.issuer_id != expected_issuers[name]).any():
                raise ValueError("Canonical issuer rows differ")
        except (ValueError, KeyError, OSError) as error:
            report["failures"].append("Identity " + name + ": " + str(error))
    if {v.get("security_id") for v in inventory} != set(all_ids):
        report["failures"].append(
            "Complete action inventory absent for every selected security and ETF"
        )
    for item in inventory:
        try:
            pinned_file(project, item["source_response"])
            if (
                item["reviewed_from"] > manifest["start"]
                or item["reviewed_through"] < manifest["end"]
                or not item["reconciliation"]
            ):
                raise ValueError("Action inventory review does not span the archive")
        except (ValueError, KeyError, OSError) as error:
            report["failures"].append("Action inventory: " + str(error))
    provisional = panel_from_frame(
        frame, all_ids, tuple(expected_issuers[n] for n in all_ids), clock, evidence="retrospective"
    )
    days = {day: i for i, day in enumerate(provisional.sessions)}
    names = {name: i for i, name in enumerate(all_ids)}
    actions, action_times, terminal = {}, {}, {}
    for action in action_data:
        try:
            name, day = action["security_id"], action["session"]
            key = (days[day], names[name])
            if key in actions:
                raise ValueError("Duplicate action step")
            for evidence in action["source_evidence"]:
                _evidence(project, evidence)
            value = _step(action["step"])
            if value.unresolved_action_reason:
                raise ValueError("Unresolved corporate action: " + value.unresolved_action_reason)
            actions[key] = value
            action_times[key] = pd.Timestamp(timestamp(action["available_at"])).value
            if value.terminal_cash is not None:
                terminal[name] = day
        except (ValueError, KeyError, TypeError, OSError) as error:
            report["failures"].append("Action ledger: " + str(error))
    provisional.actions, provisional.action_available_at = actions, action_times
    total_expected, total_present = 0, 0
    for name in all_ids:
        intervals = sorted(by_id[name], key=lambda v: v["effective_from"])
        if not intervals:
            report["failures"].append("No identity/lifecycle for " + name)
            continue
        start, end = max(manifest["start"], roster["formation_session"]), manifest["end"]
        active_days = set()
        previous = None
        for interval in intervals:
            if previous is not None and clock.shift(previous, 1) != interval["effective_from"]:
                report["failures"].append("Undocumented identity gap/overlap for " + name)
            previous = interval["effective_through"]
            active_days.update(
                d
                for d in clock.span(max(start, interval["effective_from"]), min(end, previous))
                if d[:4] != "2021"
            )
        if intervals[0]["effective_from"] > start:
            report["failures"].append("Identity does not cover formation for " + name)
        if previous < end and name not in terminal:
            report["failures"].append(
                "Unresolved terminal value after final identity interval: " + name
            )
        rows = frame.loc[
            (frame.security_id == name) & (frame.session >= start) & (frame.session <= end)
        ]
        observed = set(rows.session)
        if observed - active_days:
            report["failures"].append(
                "Quote after old-security exit or outside identity interval: " + name
            )
        missing_days = sorted(active_days - observed)
        coverage = len(active_days & observed) / max(len(active_days), 1)
        report["coverage"].append(
            {
                "security_id": name,
                "expected_active_sessions": len(active_days),
                "observed_active_sessions": len(active_days & observed),
                "coverage": coverage,
                "missing_sessions": missing_days,
                "terminal_session": terminal.get(name),
            }
        )
        total_expected += len(active_days)
        total_present += len(active_days & observed)
        # A concentrated gap fails even if aggregate coverage exceeds 98%.
        if coverage < 0.98:
            report["failures"].append(f"Concentrated active-bar gap {name}: {coverage:.4%}")
        if name in terminal:
            t, n = days[terminal[name]], names[name]
            if t == 0:
                report["failures"].append("Exit has no preceding eligible quote: " + name)
            else:
                try:
                    capital_path(provisional.prices[t - 1, n, 3], [provisional.step(t, n)])
                except ValueError as error:
                    report["failures"].append(
                        "Unresolved exit consideration " + name + ": " + str(error)
                    )
    for (t, n), action in actions.items():
        if action.distributions:
            try:
                end = min(t + 62, len(provisional.sessions) - 1)
                # Do not bridge the reserve; an earlier verified terminal absorbs it.
                while (
                    end > t
                    and clock.shift(provisional.sessions[t], end - t) != provisional.sessions[end]
                ):
                    end -= 1
                capital_path(
                    provisional.prices[t - 1, n, 3],
                    [provisional.step(i, n) for i in range(t, end + 1)],
                )
            except ValueError as error:
                report["failures"].append(
                    "Distributed claim path " + all_ids[n] + ": " + str(error)
                )
    report["aggregate_coverage"] = total_present / max(total_expected, 1)
    if report["aggregate_coverage"] < 0.98:
        report["failures"].append("Aggregate active-bar coverage below 98%")
    # Known real edge cases must be exercised by the actual canonical records.
    critical = {
        "NOV": ("CUSIP:637071101", "2014-06-02"),
        "PCP": ("CUSIP:740189105", "2016-01-29"),
        "DTV": ("CUSIP:25490A309", "2015-07-24"),
    }
    nov_name, nov_day = critical["NOV"]
    nov = actions.get((days.get(nov_day, -1), names[nov_name]))
    if (
        nov is None
        or len(nov.distributions) != 1
        or not np.isclose(nov.distributions[0].ratio, 0.25)
    ):
        report["failures"].append(
            "NOV continuing-parent 1/4-share distribution not explicitly reconciled"
        )
    pcp_name, _ = critical["PCP"]
    pcp_day = terminal.get(pcp_name)
    pcp = actions.get((days.get(pcp_day, -1), names[pcp_name]))
    if pcp is None or not np.isclose(pcp.terminal_cash, 235):
        report["failures"].append(
            "PCP verified $235 cash consideration missing; final quote is not the payout"
        )
    dtv_name, dtv_day = critical["DTV"]
    if (
        dtv_name not in terminal
        or (frame.loc[frame.security_id == dtv_name, "session"] > dtv_day).any()
    ):
        report["failures"].append("DTV old-security exit/ticker-reuse guard failed")
    wmt = "CUSIP:931142103"
    if manifest["end"] >= "2024-02-26":
        before, after = days.get("2024-02-23"), days.get("2024-02-26")
        if before is None or after is None:
            report["failures"].append("WMT raw-basis split probe dates absent")
        else:
            n = names[wmt]
            split = provisional.step(after, n).split_ratio
            ratio = provisional.prices[before, n, 3] / provisional.prices[after, n, 3]
            if not np.isclose(split, 3) or not 2 < ratio < 4:
                report["failures"].append(
                    "WMT raw-quote 3-for-1 split probe failed; "
                    "adjusted prices cannot be multiplied again"
                )
    # Verify the actual raw-source overlap, not a pasted pass/fail assertion.
    try:
        overlap_path = pinned_file(project, manifest["overlap_prices"])
        overlap = pd.read_parquet(
            overlap_path, filters=[("session", ">=", "2018-01-01"), ("session", "<=", "2018-03-27")]
        )
        report["overlap_raw_reconciliation"] = verify_raw_quotes(
            project, overlap, manifest["sources"], identities
        )
        probe_ids = (*factor_ids, "CUSIP:931142103", "CUSIP:903293405")  # WMT, USG
        report["overlap_checks"] = []
        for name in probe_ids:
            group = overlap.loc[overlap.security_id == name]
            if (
                group.duplicated(["session", "source_id"]).any()
                or set(group.source_id) - source_ids
            ):
                raise ValueError("Ambiguous/unreviewed overlap source for " + name)
            counts = group.groupby("session").source_id.nunique()
            common = counts[counts >= 2].index
            if len(common) < 20:
                raise ValueError("Fewer than 20 matched source sessions for " + name)
            paired = group.loc[group.session.isin(common)]
            price_spread = (
                paired.groupby("session")[["open", "high", "low", "close"]]
                .agg(lambda v: v.max() - v.min())
                .to_numpy()
            )
            volume = paired.groupby("session").volume.agg(["min", "max"])
            max_volume_relative = float(
                ((volume["max"] - volume["min"]) / volume["max"].clip(lower=1)).max()
            )
            if (
                np.max(price_spread) > 0.011
                or max_volume_relative > 0.01
                or (paired.price_basis != "as_traded_unadjusted").any()
            ):
                raise ValueError("Overlap basis/OHLC/volume disagreement for " + name)
            report["overlap_checks"].append(
                {
                    "security_id": name,
                    "matched_sessions": len(common),
                    "max_price_difference": float(np.max(price_spread)),
                    "max_relative_volume_difference": max_volume_relative,
                }
            )
    except (ValueError, KeyError, OSError) as error:
        report["failures"].append("Source continuation: " + str(error))
    report["heldout_issuer_count"] = len(roster["heldout_issuer_ids"])
    report["heldout_interpretation"] = (
        "illustrative (<5 original held-out issuers)"
        if report["heldout_issuer_count"] < 5
        else "held-out issuer subset"
    )
    if report["failures"]:
        raise DataGateError(report)
    fit_assets = np.asarray(
        [expected_issuers[name] not in roster["heldout_issuer_ids"] for name in asset_ids]
    )
    features = compile_features(provisional, asset_ids, factor_ids, fit_assets, clock)
    # Qualification has no need for fitted transforms. Count causal paired inputs
    # and outcome availability directly, without fitting any financial parameters.
    support = {}
    for stage, start, end in (
        ("fit", "2013-11-15", "2018-12-31"),
        ("select", "2019-01-01", "2019-12-31"),
        ("calibrate", "2020-01-01", "2020-12-31"),
        ("stress", "2022-01-01", manifest["end"]),
    ):
        end_session = clock.calendar.date_to_session(pd.Timestamp(end), direction="previous")
        cutoff = pd.Timestamp(clock.issue(end_session.strftime("%Y-%m-%d"))).value
        eligible_dates = 0
        for t, day in enumerate(provisional.sessions):
            if (
                t < 1
                or day < start
                or day > end
                or clock.shift(day, 21) > end
                or features.segment[t] != features.segment[t - 1]
            ):
                continue
            allowed = features.input_mask(t) & features.input_mask(t - 1) & fit_assets
            for n in np.flatnonzero(allowed):
                panel_n = int(features.asset_indices[n])
                label, reason = provisional.realization(t, 21, panel_n, clock)
                allowed[n] = (
                    label is not None
                    and provisional.outcome_available_at(t, 21, panel_n, clock) <= cutoff
                )
            eligible_dates += int(allowed.any())
        support[stage] = eligible_dates
        if not eligible_dates:
            report["failures"].append("No qualified paired date panels for " + stage)
    report["qualified_paired_dates_by_stage"] = support
    if report["failures"]:
        raise DataGateError(report)
    report.update(
        financial_optimization_enabled=True,
        roster_hash=roster["roster_hash"],
        manifest_hash=manifest["manifest_hash"],
        formation_session=roster["formation_session"],
    )
    contract = {
        "evidence": "retrospective",
        "manifest_hash": manifest["manifest_hash"],
        "manifest_file": str(path.relative_to(project)),
        "formation_roster_hash": roster["roster_hash"],
        "qualification_hash": digest(report),
    }
    return provisional, features, fit_assets, contract, report


def panel_fingerprint(panel) -> str:
    h = hashlib.sha256()
    h.update(
        digest(
            {
                "sessions": panel.sessions,
                "security_ids": panel.security_ids,
                "issuer_ids": panel.issuer_ids,
                "evidence": panel.evidence,
                "actions": [
                    [int(t), int(n), asdict(v)] for (t, n), v in sorted(panel.actions.items())
                ],
                "action_available_at": [
                    [int(t), int(n), int(v)]
                    for (t, n), v in sorted(panel.action_available_at.items())
                ],
            }
        ).encode()
    )
    for array in (panel.prices, panel.splits, panel.available_at):
        h.update(str((array.dtype, array.shape)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def authorize_fit(cases, data_contract: dict, *, project: Path | None = None) -> None:
    panel = cases.features.panel
    if (
        panel.evidence == "synthetic_fixture"
        and data_contract.get("evidence") == "synthetic_fixture"
    ):
        if any(
            not name.startswith("FIXTURE_") for name in (*panel.security_ids, *panel.issuer_ids)
        ):
            raise ValueError("Nonfixture identifiers cannot enter generated-data fitting")
        return
    if (
        panel.evidence != "retrospective"
        or data_contract.get("evidence") != "retrospective"
        or project is None
    ):
        raise ValueError("Financial optimization requires the verified historical manifest loader")
    if data_contract.get("qualification_kind") == "market_response_pilot":
        from .market_data import authorize_market_fit

        authorize_market_fit(cases, data_contract, project)
        return
    path = project / data_contract.get("manifest_file", "MISSING_FINANCIAL_MANIFEST.json")
    qualified, _, fit_assets, verified_contract, _ = validate_financial_manifest(project, path)
    if (
        data_contract != verified_contract
        or not np.array_equal(cases.fit_assets, fit_assets)
        or panel_fingerprint(panel) != panel_fingerprint(qualified)
    ):
        raise ValueError("Fitting arrays/permissions differ from the verified historical manifest")
