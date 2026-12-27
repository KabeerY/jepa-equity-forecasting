"""Audit a licensed research candidate; this is not a forecasting experiment.

Source: Kamat, Arati Uday (2026), RED-LIQ-2026-v1,
https://doi.org/10.5281/zenodo.21211303, CC BY 4.0.
Reads the two original compressed files without modifying their contents.
No publisher scripts are executed. No accounts or addresses are attributed
to real-world people. The output contains aggregate diagnostics only.
"""

from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RAW = PROJECT / "data/raw/research_candidates/red_liq_2026_v1"


def load_rows(filename):
    with gzip.open(RAW / filename, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def describe(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "p95_order_statistic": ordered[int(0.95 * (len(ordered) - 1))],
        "max": max(values),
    }


def main():
    source_manifest = json.loads((RAW / "retrieval_manifest.json").read_text())
    # Enforce the exact retrieved snapshot before calculating statistics.
    for item in source_manifest["files"]:
        actual = hashlib.sha256((RAW / item["name"]).read_bytes()).hexdigest()
        assert actual == item["sha256"], item["name"]
    liquidations = load_rows("red_liq_2026_v1_liquidations.jsonl.gz")
    utilization = load_rows("red_liq_2026_v1_utilization.jsonl.gz")
    event_times = [int(row["blockTs"]) for row in liquidations]
    snapshot_times = sorted(float(row["t"]) / 1000 for row in utilization)
    tx_counts = Counter(row["txHash"] for row in liquidations)
    canonical_rows = Counter(json.dumps(row, sort_keys=True) for row in liquidations)
    # nearest ties prefer the past; this is an explicit local rule, not a
    # reproduction of any publisher join implementation.
    future_nearest = 0
    future_nearest_in_snapshot_span = 0
    in_span = 0
    missing_prior = 0
    ages = []
    nearest_leads_in_span = []
    by_year = Counter()
    by_year_future = Counter()
    by_year_missing_prior = Counter()
    for timestamp in event_times:
        year = str(datetime.fromtimestamp(timestamp, timezone.utc).year)
        by_year[year] += 1
        idx = bisect_right(snapshot_times, timestamp)
        candidates = snapshot_times[max(0, idx - 1) : min(len(snapshot_times), idx + 1)]
        nearest = min(candidates, key=lambda value: (abs(value - timestamp), value))
        if nearest > timestamp:
            future_nearest += 1
            by_year_future[year] += 1
        inside = snapshot_times[0] <= timestamp <= snapshot_times[-1]
        if inside:
            in_span += 1
            if nearest > timestamp:
                future_nearest_in_snapshot_span += 1
                nearest_leads_in_span.append(nearest - timestamp)
        if idx == 0:
            missing_prior += 1
            by_year_missing_prior[year] += 1
        else:
            ages.append(timestamp - snapshot_times[idx - 1])

    pool_keys = sorted({key for row in utilization for key in row["pools"]})
    pool_fields = sorted({key for row in utilization for pool in row["pools"].values() for key in pool})
    record_counts_by_year = {}
    for year in sorted(by_year):
        counts = Counter(json.dumps(row, sort_keys=True) for row in liquidations if row["iso"].startswith(year))
        record_counts_by_year[year] = {
            "stored_rows": sum(counts.values()),
            "distinct_stored_records_not_verified_unique_events": len(counts),
            "record_multiplicity_distribution": dict(sorted(Counter(counts.values()).items())),
        }
    distinct_span = 0
    distinct_future = 0
    for serialized in canonical_rows:
        timestamp = int(json.loads(serialized)["blockTs"])
        if snapshot_times[0] <= timestamp <= snapshot_times[-1]:
            distinct_span += 1
            idx = bisect_right(snapshot_times, timestamp)
            candidates = snapshot_times[max(0, idx - 1) : min(len(snapshot_times), idx + 1)]
            nearest = min(candidates, key=lambda value: (abs(value - timestamp), value))
            distinct_future += nearest > timestamp
    results = {
        "kind": "local_file_and_temporal_join_audit_not_on_chain_validation",
        "source": {k: source_manifest[k] for k in ["source_record", "record_doi", "title", "license", "creators", "retrieved_at_utc"]},
        "liquidations": {
            "rows": len(liquidations),
            "fields": sorted({key for row in liquidations for key in row}),
            "year_counts_utc": dict(sorted(by_year.items())),
            "min_time_utc": iso(min(event_times)),
            "max_time_utc": iso(max(event_times)),
            "adjacent_timestamp_reversals": sum(a > b for a, b in zip(event_times, event_times[1:])),
            "unique_transaction_hashes": len(tx_counts),
            "transactions_with_multiple_rows": sum(n > 1 for n in tx_counts.values()),
            "rows_beyond_one_per_transaction": sum(n - 1 for n in tx_counts.values()),
            "max_rows_per_transaction": max(tx_counts.values()),
            "exact_duplicate_rows_beyond_first": sum(n - 1 for n in canonical_rows.values()),
            "distinct_stored_records_not_verified_unique_events": len(canonical_rows),
            "record_multiplicity_by_year": record_counts_by_year,
            "has_log_index": any("logIndex" in row or "log_index" in row for row in liquidations),
            "unique_liquidatee_addresses": len({row["liquidatee"] for row in liquidations}),
            "contains_non_liquidated_risk_set": False,
        },
        "utilization": {
            "rows": len(utilization),
            "min_time_utc": iso(snapshot_times[0]),
            "max_time_utc": iso(snapshot_times[-1]),
            "unique_timestamps": len(set(snapshot_times)),
            "pool_keys": pool_keys,
            "pool_fields": pool_fields,
            "n_pools_value_counts": dict(Counter(row["n_pools"] for row in utilization)),
            "consecutive_snapshot_gap_seconds": describe([b - a for a, b in zip(snapshot_times, snapshot_times[1:])]),
        },
        "local_nearest_vs_backward_join": {
            "timestamp_basis": "event blockTs seconds vs utilization t milliseconds; true public availability may be later",
            "nearest_tie_rule": "prefer past",
            "nearest_snapshot_later_than_event_rows": future_nearest,
            "nearest_future_counts_by_event_year": dict(sorted(by_year_future.items())),
            "events_inside_snapshot_time_span": in_span,
            "nearest_future_inside_snapshot_span_rows": future_nearest_in_snapshot_span,
            "nearest_future_inside_snapshot_span_fraction": future_nearest_in_snapshot_span / in_span if in_span else None,
            "future_lead_seconds_inside_span": describe(nearest_leads_in_span),
            "distinct_stored_records_inside_span": distinct_span,
            "nearest_future_distinct_stored_records_inside_span": distinct_future,
            "nearest_future_distinct_stored_records_fraction": distinct_future / distinct_span if distinct_span else None,
            "no_snapshot_at_or_before_event_rows": missing_prior,
            "missing_prior_counts_by_event_year": dict(sorted(by_year_missing_prior.items())),
            "backward_snapshot_age_seconds_when_available": describe(ages),
        },
        "limitations": [
            "No independent RPC/block-explorer verification of logs, completeness, or USD prices.",
            "Repeated transaction hashes may be valid separate log events, not duplicates.",
            "Missing log index prevents canonical event identity and within-transaction ordering from these fields alone.",
            "Backward observation time is necessary but not sufficient for point-in-time public availability.",
            "Event-only data cannot identify prospective liquidation risk without the exposed non-event population.",
        ],
    }
    (HERE / "red_liq_audit.json").write_text(json.dumps(results, indent=2) + "\n")
    # A compact manifest is versioned; source bytes stay in ignored data/raw.
    (HERE / "red_liq_source_manifest.json").write_text(json.dumps(source_manifest, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
